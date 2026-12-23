package inkling

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// DraftConfig describes the dense masked transformer and its recurrent
// token head. Both live in the companion mtp.safetensors file.
type DraftConfig struct {
	Hidden       int     `json:"hidden_size"`
	Layers       int     `json:"num_hidden_layers"`
	Heads        int     `json:"num_attention_heads"`
	KV           int     `json:"num_key_value_heads"`
	Dim          int     `json:"head_dim"`
	Intermediate int     `json:"intermediate_size"`
	MaxLen       int     `json:"max_position_embeddings"`
	Epsilon      float32 `json:"rms_norm_eps"`
	Theta        float64 `json:"rope_theta"`
	Local        []int   `json:"local_layer_ids"`
	Window       int     `json:"sliding_window_size"`
	Block        int     `json:"block_size"`
	Rank         int     `json:"markov_rank"`
	Head         string  `json:"markov_head_type"`
	Targets      []int   `json:"target_layer_ids"`
	QBias        bool    `json:"q_bias"`
	OBias        bool    `json:"o_bias"`
}

func (m *Config) PlanMTP(c graph.Config, s *checkpoint.Snapshot, limit int, dir string) (*graph.Program, error) {
	if err := m.Validate(c); err != nil {
		return nil, err
	}
	a := m.MTP
	visits := c.Layers + (m.Loop.Passes-1)*(m.Loop.End-m.Loop.Start)
	if a == nil || a.Block != 8 || a.Hidden != c.Hidden || a.Layers != 3 || a.Heads != c.Heads ||
		a.KV != c.KVHeads || a.Dim != c.Dim || a.Intermediate <= 0 || a.Intermediate%32 != 0 ||
		a.Intermediate > 65536 || a.MaxLen < limit || a.Epsilon <= 0 || a.Theta <= 0 || a.Theta > math.MaxFloat32 ||
		!slices.Equal(a.Local, []int{0, 2}) || a.Window != m.Window || a.QBias || a.OBias ||
		a.Head != "rnn_hidden" || a.Rank < 32 || a.Rank > 1024 || a.Rank%32 != 0 ||
		len(a.Targets) != 4 || !slices.IsSorted(a.Targets) || a.Targets[0] < 0 || a.Targets[3] != visits ||
		len(slices.Compact(slices.Clone(a.Targets))) != 4 {
		return nil, errors.New("unsupported Inkling DSpark configuration")
	}
	draft, err := checkpoint.OpenShard(filepath.Join(dir, "mtp.safetensors"))
	if err != nil {
		return nil, err
	}
	return m.plan(c, s, limit, draft)
}

func (a *DraftConfig) attach(p *graph.Program, s *checkpoint.Snapshot, limit int, features, embedding, embedNorm, head *graph.Buffer, padded int) error {
	p.Config.Theta = a.Theta // Only the draft uses rotary positions.
	h, f, d, r := a.Hidden, a.Intermediate, a.Dim, a.Rank
	q, kv := a.Heads*d, a.KV*d
	alloc, op := p.Alloc, p.Op
	var err error
	weight := func(name string, vector bool, shape ...int) *graph.Buffer {
		t := s.Tensors[name]
		if err == nil && (t.DType != "BF16" || !slices.Equal(t.Shape, shape)) {
			err = fmt.Errorf("Inkling DSpark %s: expected BF16 %v, got %s %v", name, shape, t.DType, t.Shape)
		}
		n := 1
		for _, size := range shape {
			n *= size
		}
		b := alloc(n)
		b.Name, b.Keep, b.Vector, b.Tensor = "mtp."+name, true, vector, t
		return b
	}
	project := func(dst, src *graph.Buffer, name string) {
		op("project", dst, src, nil, weight(name+".weight", false, dst.N, src.N), dst.N, src.N, 0, 0)
	}
	norm := func(dst, src *graph.Buffer, name string) {
		op("rms", dst, src, weight(name+".weight", true, h), nil, 1, h, 0, graph.RMSPlain).Epsilon = a.Epsilon
	}
	// Populate draft K/V for each committed target position. Verification
	// may write beyond the accepted prefix. The next block overwrites it.
	fuse := weight("fuse_weight", true, a.Layers+1, len(a.Targets))
	mixed := alloc(h)
	mix := func(i int, pre string) {
		op("ds_mix", mixed, features, weight(pre+"dflare_norm.weight", true, h), fuse, 1, h, i, 0).Epsilon = a.Epsilon
	}
	type layer struct {
		keys, values  *graph.Buffer
		window, slots int
	}
	key := alloc(kv)
	inject := func(l layer, src *graph.Buffer, name, suffix string) {
		project(key, src, name+"k_proj"+suffix)
		v := weight(name+"v_proj"+suffix+".weight", false, kv, h)
		op("project", l.values, src, nil, v, kv, h, kv, 0).Slots = l.slots
		gain := weight(name+"k_norm"+suffix+".weight", true, d)
		rot := op("rope4", l.keys, key, gain, nil, a.KV, d, kv, 7)
		rot.Slots, rot.Epsilon = l.slots, a.Epsilon
	}
	layers := make([]layer, a.Layers)
	for i := range layers {
		pre := fmt.Sprintf("layers.%d.", i)
		l := layer{slots: limit}
		if slices.Contains(a.Local, i) {
			// The whole masked block sees the same preceding window.
			l.window = a.Window
			l.slots = min(limit, a.Window+MaxBatch+a.Block)
		}
		l.keys, l.values = alloc(l.slots*kv), alloc(l.slots*kv)
		if l.window == 0 {
			l.keys.KVRows, l.values.KVRows = limit, limit
		}
		layers[i] = l
		mix(i, pre)
		inject(l, mixed, pre+"self_attn.", "_ctx")
	}
	mix(a.Layers, "markov_head.")
	history := alloc(limit * h)
	history.KVRows = limit
	op("tap", history, mixed, nil, nil, 1, h, h, 0)

	target := p.Steps
	p.Steps = nil
	// Normalize the known anchor with the target embedding norm. All
	// remaining rows begin as the learned mask, with no vocabulary ID.
	x, normed, branch := alloc(h), alloc(h), alloc(h)
	op("embed4", x, nil, nil, embedding, 1, h, 0, 0)
	op("rms", x, x, embedNorm, nil, 1, h, 0, graph.RMSPlain)
	op("ds_mask", x, nil, weight("mask_embed", true, h), nil, h/32, h, 0, 0)
	query, rot, attn := alloc(q), alloc(q), alloc(q)
	score := alloc(a.Heads * limit)
	ff, up := alloc(f), alloc(f)
	for i, l := range layers {
		pre := fmt.Sprintf("layers.%d.", i)
		name := pre + "self_attn."
		norm(normed, x, pre+"input_layernorm")
		project(query, normed, name+"q_proj")
		inject(l, normed, name, "")
		op("rope4", rot, query, weight(name+"q_norm.weight", true, d), nil, a.Heads, d, 0, 7).Epsilon = a.Epsilon
		op("score", score, rot, l.keys, nil, a.Heads, d, kv, a.Heads/a.KV)
		op("softmax", score, score, nil, nil, a.Heads, d, 0, 0)
		op("mix", attn, score, l.values, nil, q, d, kv, a.Heads/a.KV)
		for j := len(p.Steps) - 3; j < len(p.Steps); j++ {
			s := &p.Steps[j]
			s.Bidirectional, s.Window, s.Slots = true, l.window, l.slots
		}
		project(branch, attn, name+"o_proj")
		op("add", x, x, branch, nil, 1, h, 0, 0)
		norm(normed, x, pre+"post_attention_layernorm")
		project(ff, normed, pre+"mlp.gate_proj")
		project(up, normed, pre+"mlp.up_proj")
		op("gate", ff, ff, up, nil, 1, f, 0, 0)
		project(branch, ff, pre+"mlp.down_proj")
		op("add", x, x, branch, nil, 1, h, 0, 0)
	}
	norm(normed, x, "norm")
	contexts := alloc(2 * h)
	op("ds_context", contexts, normed, history, nil, h/32, h, 0, 0)

	// The Markov head consumes each preceding winner. Keep the recurrence
	// on the GPU and read back only the proposed IDs. The full target
	// vocabulary projection is shared, including its unpadded row limit.
	vocab := p.Config.Vocab
	proposals := alloc(a.Block - 1)
	codes := weight("markov_head.markov_w1.weight", false, padded, r)
	input, raw := alloc(2*r+2*h), alloc(3*r)
	recurrent := weight("markov_head.rnn_proj.weight", false, 3*r, input.N)
	rbias := weight("markov_head.rnn_proj.bias", true, 3*r)
	hidden := weight("markov_head.hidden_out.weight", false, h, r)
	hbias := weight("markov_head.hidden_out.bias", true, h)
	parts := (vocab + 511) / 512
	logits, winners := alloc(vocab), alloc(2*parts)
	var per int
	for i := 1; i < a.Block; i++ {
		begin := len(p.Steps)
		op("ds_input", input, proposals, contexts, codes, max(h, r)/32, h, r, 0)
		op("project", raw, input, nil, recurrent, 3*r, input.N, 0, 0)
		op("ds_gate", input, raw, rbias, nil, r/32, r, 0, 0)
		op("project", branch, input, nil, hidden, h, r, 0, 0)
		op("ds_add", branch, contexts, hbias, nil, h/32, h, 0, 0)
		op("project", logits, branch, nil, head, vocab, h, 0, 0)
		op("ds_pick", winners, logits, nil, nil, parts, vocab, 0, 0)
		op("ds_pick", proposals, winners, nil, nil, 1, parts, 0, 1)
		for j := begin; j < len(p.Steps); j++ {
			p.Steps[j].Iteration = i
		}
		per = len(p.Steps) - begin
	}
	p.Draft = &graph.Draft{Steps: p.Steps, Block: a.Block, MarkovSteps: per}
	p.Steps = target
	return err
}
