package inkling

import (
	"fmt"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// MaxBatch is the maximum number of prompt rows written into the sliding
// KV ring before attention consumes the preceding window.
const MaxBatch = 2048

type builder struct {
	*graph.Program
	m       *Config
	source  *checkpoint.Snapshot
	weights map[string]*graph.Buffer
	err     error
	limit   int

	// Scratch rows are shared across physical layers and visits.
	stack, current, partial, message, joined, down, gain, forget  *graph.Buffer
	norm                                                          [3]*graph.Buffer
	q, k, v, rel, sink, gate, dynamic, attended, projected, score *graph.Buffer
	mlp, router, choices, up, out                                 *graph.Buffer
}

func (b *builder) weight(name string, vector bool, shape ...int) *graph.Buffer {
	name = "model.llm." + name
	if v := b.weights[name]; v != nil {
		return v
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := b.Alloc(n)
	v.Name, v.Keep, v.Vector = name, true, vector
	v.Tensor = b.source.Tensors[name]
	if b.err == nil && (!v.Tensor.Float() || !slices.Equal(v.Tensor.Shape, shape)) {
		b.err = fmt.Errorf("%s: expected floating-point %v, got %s %v", name, shape, v.Tensor.DType, v.Tensor.Shape)
	}
	b.weights[name] = v
	return v
}

func (b *builder) experts(name string, rows, cols int) *graph.Buffer {
	name = "model.llm." + name
	if v := b.weights[name]; v != nil {
		return v
	}
	v := b.Alloc(b.m.Experts * rows * cols)
	v.Name = name
	if b.err == nil {
		v.Packed, b.err = b.source.InklingExperts(name, b.m.Experts, rows, cols)
	}
	b.weights[name] = v
	return v
}
func (b *builder) project(dst, x *graph.Buffer, name string) {
	w := b.weight(name, false, dst.N, x.N)
	b.Op("project", dst, x, nil, w, dst.N, x.N, 0, 0)
}
func (b *builder) normalize(dst, x *graph.Buffer, name string) {
	h := b.Config.Hidden
	b.Op("rms", dst, x, b.weight(name, true, h), nil, 1, h, 0, graph.RMSPlain)
}

// A depth-attention bank holds the normalized input to each completed
// six-layer block and one slot for the current partial residual.
func (b *builder) push(bank, x *graph.Buffer, slot int) {
	b.Op("ik_push", bank, x, nil, nil, 1, b.Config.Hidden, slot, 0)
}
func (b *builder) mix(dst, bank, query *graph.Buffer, count, row int) {
	b.Op("ik_depth", dst, bank, query, nil, 1, b.Config.Hidden, count, row)
}

// Read a message from the preceding pass through the core. Q and MLP
// queries alternate in one tensor, K and V in the other.
func (b *builder) control(x, bank *graph.Buffer, layer, channel int, prefix string) {
	m, h := b.m, b.Config.Hidden
	count := (m.Loop.End - m.Loop.Start) / m.Block
	table := "middle_cycle_cross_pass_queries"
	if channel == 1 || channel == 2 {
		table = "middle_cycle_cross_pass_kv_queries"
	}
	row := 2*(layer-m.Loop.Start) + channel/2
	query := b.weight(table, true, 2*(m.Loop.End-m.Loop.Start), h)
	b.mix(b.message, bank, query, count, row)
	name := prefix + "controllers." + [4]string{"attn", "k", "v", "mlp"}[channel] + "."
	b.Op("ik_join", b.joined, x, b.message, nil, 2, h, 0, 0)
	b.project(b.down, b.joined, name+"down_weight")
	b.project(b.gain, b.down, name+"gain_weight")
	b.project(b.forget, b.down, name+"forget_weight")
	b.Op("ik_control", x, b.message, b.gain, b.forget, (h+31)/32, h, 0, 0)
}

// Each visit needs an independent suffix of three raw samples. Sliding
// layers use ordinary oldest-first taps. Global K and V have a static
// lag-major matrix plus four input-dependent taps per KV head.
func (b *builder) conv(x, input *graph.Buffer, name string) *graph.Buffer {
	d := x.N
	y := b.Alloc(4 * d)
	if input == nil {
		b.Op("ik_conv", y, x, b.weight(name+".weight", true, d, 1, 4), nil, (d+31)/32, d, 0, 0)
	} else {
		b.project(b.dynamic, input, name+".weight_proj")
		b.Op("ik_conv", y, x, b.weight(name+".static_w", true, 4, d), b.dynamic, (d+31)/32, d, b.Config.Dim, 0)
	}
	return y
}

func (b *builder) attention(prefix string, local, shared bool) *graph.Buffer {
	m, c := b.m, b.Config
	heads, kheads, d := c.Heads, c.KVHeads, c.Dim
	a := prefix + "attn."
	qin, kin, vin := b.norm[0], b.norm[1], b.norm[2]
	if shared {
		kin, vin = qin, qin
	}
	b.project(b.q, qin, a+"wq_du.weight")
	b.project(b.rel, qin, a+"wr_du.weight")
	b.project(b.sink, qin, a+"attn_sink_proj.weight")
	b.project(b.gate, qin, a+"gate_attn.weight")
	slots, window, logScale := b.limit, 0, 1
	inputK, inputV := kin, vin
	if local {
		slots, window, logScale = b.Slots, b.Window, 0
		inputK, inputV = nil, nil
		b.WindowBytesPerToken += int64(8 * kheads * d)
	}
	b.KVBytesPerToken += int64(8 * kheads * d)
	b.Op("ik_clip", b.q, b.q, b.weight(a+"q_l2_clip.scale", true, heads, d), nil, heads, d, 0, logScale).QueryScale = m.QClip
	b.Op("ik_clip", b.rel, b.rel, b.weight(a+"rel_l2_clip.scale", true, heads, m.Rel), nil, heads, m.Rel, 0, logScale).QueryScale = m.RClip
	stride := kheads * d
	keys, values := b.Alloc(slots*stride), b.Alloc(slots*stride)
	if !local {
		keys.KVRows, values.KVRows = b.limit, b.limit
	}
	b.project(b.k, kin, a+"wk_dv.weight")
	k := b.conv(b.k, inputK, a+"k_sconv")
	kop := b.Op("ik_clip", keys, k, nil, nil, kheads, d, stride, 2)
	kop.QueryScale, kop.Slots = m.QClip, slots
	b.project(b.v, vin, a+"wv_dv.weight")
	v := b.conv(b.v, inputV, a+"v_sconv")
	b.Op("ik_clip", values, v, nil, nil, kheads, d, stride, 3).Slots = slots
	// The relative bias is zero after the first 1024 lags. The learned
	// per-head sink is an extra softmax entry with a zero value.
	set := func(op *graph.Step) { op.Window, op.Slots = window, slots }
	set(b.Op("score", b.score, b.q, keys, nil, heads, d, stride, heads/kheads))
	bias := b.weight(a+"rel_logits_proj.proj", true, m.Rel, m.Extent)
	set(b.Op("ik_softmax", b.score, b.rel, b.sink, bias, heads, m.Rel, m.Extent, 0))
	set(b.Op("mix", b.attended, b.score, values, nil, heads*d, d, stride, heads/kheads))
	b.Op("gate4", b.attended, b.attended, b.gate, nil, heads, d, 0, 1)
	b.project(b.projected, b.attended, a+"wo_ud.weight")
	return b.conv(b.projected, nil, prefix+"attn_sconv")
}

func (b *builder) feedForward(prefix string) *graph.Buffer {
	c, m := b.Config, b.m
	h, f := c.Hidden, c.Intermediate
	b.normalize(b.mlp, b.mlp, prefix+"mlp_norm.weight")
	name := prefix + "mlp."
	b.project(b.router, b.mlp, name+"gate.weight")
	bias := b.weight(name+"gate.bias", true, m.Experts)
	b.Op("m_route", b.choices, b.router, bias, nil, 1, m.Experts, m.TopK, 0).QueryScale = m.Scale
	gateUp := b.experts(name+"experts.w13_weight", 2*f, h)
	down := b.experts(name+"experts.w2_weight", h, f)
	b.Op("expert_in", b.up, b.mlp, b.choices, gateUp, m.TopK*f, h, f, 0)
	b.Op("expert_out", b.out, b.up, b.choices, down, h, f, h, m.TopK)
	return b.conv(b.out, nil, prefix+"mlp_sconv")
}

func (b *builder) visit(x, dst, previous *graph.Buffer, i int) {
	h, m := b.Config.Hidden, b.m
	block := (i + m.Block - 1) / m.Block
	local := slices.Contains(m.Local, i)
	prefix := fmt.Sprintf("layers.%d.", i)
	b.push(b.stack, x, block)
	var query *graph.Buffer
	if i > 0 {
		dims := []int{h}
		if !local {
			dims = []int{3, h}
		}
		query = b.weight(fmt.Sprintf("attn_res.attn_queries.%d", i-1), true, dims...)
	}
	// For a local visit the three inputs share a depth query, but each
	// controller consumes the original mix and a different message.
	shared := local && previous == nil
	for j, d := range b.norm {
		if shared && j > 0 {
			break
		}
		input := x
		if query != nil {
			row := j
			if local {
				row = 0
			}
			b.mix(d, b.stack, query, block+1, row)
			input = d
		}
		if previous != nil {
			b.control(d, previous, i, j, prefix)
		}
		weight := "attn_norm.weight"
		if !local {
			weight = [3]string{"q", "k", "v"}[j] + "_input_norm.weight"
		}
		b.normalize(d, input, prefix+weight)
	}
	residual := b.attention(prefix, local, shared)
	if i%m.Block == 0 {
		block++
	} else {
		b.Op("add", b.partial, x, residual, nil, 1, h, 0, 0)
		residual = b.partial
	}
	b.push(b.stack, residual, block)
	ffquery := b.weight(fmt.Sprintf("attn_res.mlp_queries.%d", i), true, h)
	b.mix(b.mlp, b.stack, ffquery, block+1, 0)
	if previous != nil {
		b.control(b.mlp, previous, i, 3, prefix)
	}
	ff := b.feedForward(prefix)
	b.Op("add", dst, residual, ff, nil, 1, h, 0, 0)
}

func (m *Config) Plan(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	return m.plan(c, s, limit, nil)
}

func (m *Config) plan(c graph.Config, s *checkpoint.Snapshot, limit int, draft *checkpoint.Snapshot) (*graph.Program, error) {
	if err := m.Validate(c); err != nil {
		return nil, err
	}
	if limit < 1 || limit > c.MaxLen {
		return nil, fmt.Errorf("invalid Inkling context %d", limit)
	}
	p := &graph.Program{Config: c, Window: m.Window, Slots: min(limit, m.Window+MaxBatch)}
	b := &builder{Program: p, m: m, source: s, weights: make(map[string]*graph.Buffer), limit: limit}
	h, d, k := c.Hidden, c.Heads*c.Dim, c.KVHeads*c.Dim
	alloc := p.Alloc
	b.stack = alloc((1 + c.Layers/m.Block) * h)
	b.current, b.partial = alloc(h), alloc(h)
	b.message, b.joined, b.down, b.gain, b.forget = alloc(h), alloc(2*h), alloc(m.Loop.Rank), alloc(h), alloc(h)
	for i := range b.norm {
		b.norm[i] = alloc(h)
	}
	b.q, b.k, b.v, b.rel, b.sink, b.gate = alloc(d), alloc(k), alloc(k), alloc(c.Heads*m.Rel), alloc(c.Heads), alloc(d)
	b.dynamic, b.attended, b.projected, b.score = alloc(c.KVHeads*4), alloc(d), alloc(h), alloc(c.Heads*limit)
	b.mlp, b.router, b.choices, b.up, b.out = alloc(h), alloc(m.Experts), alloc(2*m.TopK), alloc(m.TopK*c.Intermediate), alloc(h)

	embedding := b.weight("embed.weight", false, m.Padded, h)
	p.Op("embed4", b.current, nil, nil, embedding, 1, h, 0, 0)
	b.normalize(b.current, b.current, "embed_norm.weight")
	// DSpark observes the unnormalized residual entering a visit, plus
	// the final normalized state. Count repeated visits individually.
	var features *graph.Buffer
	if draft != nil {
		features = alloc(len(m.MTP.Targets) * h)
	}
	visit := 0
	capture := func(x *graph.Buffer) {
		if features != nil {
			if j := slices.Index(m.MTP.Targets, visit); j >= 0 {
				p.Op("tap", features, x, nil, nil, 1, h, 0, j*h)
			}
		}
		visit++
	}
	anchor := alloc(h)
	for i := 0; i < m.Loop.Start; i++ {
		dst := b.current
		if i+1 == m.Loop.Start {
			dst = anchor
		}
		capture(b.current)
		b.visit(b.current, dst, nil, i)
	}
	// Restart at the same anchor on every pass. Only completed blocks of
	// the preceding core feed the gates. The prelude slots stay in place.
	bankSize := (m.Loop.End - m.Loop.Start) / m.Block * h
	banks := [2]*graph.Buffer{alloc(bankSize), alloc(bankSize)}
	var previous *graph.Buffer
	for pass := 0; pass < m.Loop.Passes; pass++ {
		next := banks[pass%2]
		x := anchor
		for i := m.Loop.Start; i < m.Loop.End; i++ {
			capture(x)
			b.visit(x, b.current, previous, i)
			x = b.current
			if (i+1)%m.Block == 0 && pass+1 < m.Loop.Passes {
				b.push(next, x, (i-m.Loop.Start)/m.Block)
			}
		}
		previous = next
	}
	for i := m.Loop.End; i < c.Layers; i++ {
		capture(b.current)
		b.visit(b.current, b.current, nil, i)
	}
	p.Output = len(p.Steps)
	nb := c.Layers / m.Block
	b.push(b.stack, b.current, nb)
	b.mix(b.mlp, b.stack, b.weight("attn_res.output_query", true, h), nb+1, 0)
	b.normalize(b.mlp, b.mlp, "norm.weight")
	head := b.weight("unembed.weight", false, m.Padded, h)
	if b.err == nil && draft != nil {
		capture(b.mlp)
		if err := m.MTP.attach(p, draft, limit, features, embedding, b.weight("embed_norm.weight", true, h), head, m.Padded); err != nil {
			return nil, err
		}
		p.Output = len(p.Steps)
	}
	p.Op("project", alloc(c.Vocab), b.mlp, nil, head, c.Vocab, h, 0, 0)
	if b.err != nil {
		return nil, b.err
	}
	return p, nil
}
