package engine

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
)

// Exercise the language graph without downloading the preview. One GDP
// block feeds a routed MoE, then one attention block and a dense FFN.
func mistralFixture(t *testing.T) *graph.Program {
	return mistralProgram(t, false)
}

func mistralProgram(t *testing.T, mtp bool) *graph.Program {
	t.Helper()
	const h, vocab = 64, 272
	cfg := graph.Config{Type: "mistral5_nano", Hidden: h, Intermediate: 128, Vocab: vocab, Heads: 1, KVHeads: 1, Dim: 128, Epsilon: 1e-5}
	m := &mistral.Config{Pattern: "ME*-", DSA: mistral.Indexer{Top: 12, Heads: 4, Dim: 128, Epsilon: 1e-6}}
	m.GDP.Heads, m.GDP.Values, m.GDP.K, m.GDP.V, m.GDP.Steps = 1, 1, 128, 64, 3
	m.MoE.Experts, m.MoE.Top, m.MoE.Latent, m.MoE.Width = 4, 2, h, 128
	s := &checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{}}
	path := filepath.Join(t.TempDir(), "weights")
	var data []byte
	rng := rand.New(rand.NewPCG(7, 3))
	tensor := func(name, dtype string, shape ...int) {
		off := len(data)
		n := 1
		for _, d := range shape {
			n *= d
		}
		for range n {
			if dtype == "U8" {
				v := byte(rng.Uint32())
				if shape[1] <= 4 {
					v = byte(121 + rng.Uint32()%3)
				}
				data = append(data, v)
			} else {
				v := (rng.Float32() - 0.5) * 0.2
				if len(shape) == 1 && n >= h {
					v += 1
				}
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
		}
		s.Tensors[name] = checkpoint.Tensor{DType: dtype, Shape: shape, File: path, Offset: int64(off), Size: int64(len(data) - off)}
	}
	add := func(name string, dims ...int) { tensor(name, "F32", dims...) }
	add("tok_embeddings.weight", vocab, h)
	add("wide_residual_readout.read_logit", 3)
	add("norm.weight", h)
	add("output.weight", vocab, h)
	route := func(pre string) {
		add(pre+"shortcut_moe_pre_norm.weight", h)
		add(pre+"gate.weight", 4, h)
		add(pre+"router_biases", 4)
		add(pre+"routed_expert_down_proj.weight", h, h)
		add(pre+"routed_expert_up_proj.weight", h, h)
		add(pre+"routed_expert_norm.weight", h)
		add(pre+"shared_experts.w1.weight", 128, h)
		add(pre+"shared_experts.w2.weight", h, 128)
		for e := range 4 {
			for j, shape := range [][2]int{{128, h}, {h, 128}} {
				name := fmt.Sprintf("%sexperts.%d.w%d.weight", pre, e, j+1)
				tensor(name, "U8", shape[0], shape[1]/2)
				tensor(name+"_scale", "U8", shape[0], shape[1]/32)
			}
		}
	}
	attention := func(a string) {
		for _, proj := range []string{"wq", "wk", "wv"} {
			add(a+proj+".weight", 128, h)
		}
		add(a+"wo.weight", h, 128)
	}
	for _, i := range []int{0, 2, 3} {
		pre := fmt.Sprintf("layers.%d.", i)
		branch := func(name string) {
			add(pre+name+"_norm.weight", h)
			add(pre+name+"_connection.reader.read_logit", 3)
			add(pre+name+"_connection.writer.write_logit", 3)
			add(pre+name+"_connection.writer.discount.retention_logit", 3)
		}
		if i != 3 {
			branch("attention")
		}
		if i != 2 {
			branch("ffn")
		}
		a := pre + "attention."
		switch i {
		case 0:
			for j, name := range []string{"q", "k", "v"} {
				d := []int{128, 384, 192}[j]
				add(a+"w"+name+".weight", d, h)
				add(a+name+"_conv1d.weight", d, 4)
			}
			add(a+"w_decay.weight", 1, h)
			add(a+"decay.A_log", 1)
			add(a+"decay.dt_bias", 1)
			add(a+"w_beta.weight", 3, h)
			add(a+"wo_gate.weight", 64, h)
			add(a+"o_norm.weight", 64)
			add(a+"wo.weight", h, 64)
			add(pre+"shortcut_moe_reader.read_logit", 3)
			route(pre)
		case 2:
			attention(a)
		case 3:
			add(pre+"ffn.ffn.w1.weight", 128, h)
			add(pre+"ffn.ffn.w2.weight", h, 128)
		}
	}
	if mtp {
		m.MTP.Layers = 1
		m.MTP.Activation = "-1"
		m.MTP.Norm = "megatron"
		m.MTP.NoPE = "nope"
		m.MTP.MoE, m.MTP.Shortcut = true, true
		m.MTP.DSA = m.DSA
		add("mtp_linear.weight", h, 2*h)
		for _, name := range []string{"mtp_norm", "mtp_norm_e", "mtp_norm_h", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm"} {
			add(name+".weight", h)
		}
		attention("mtp_layers.0.attention.")
		route("mtp_layers.0.")
	}
	// Append the indexer weights last to keep the dense reference fixed.
	index := func(pre string) {
		for _, part := range []string{"weight", "bias"} {
			add(pre+"q_input_norm."+part, h)
			add(pre+"k_norm."+part, m.DSA.Dim)
		}
		add(pre+"wk.weight", m.DSA.Dim, h)
		add(pre+"wq_b.weight", m.DSA.Heads*m.DSA.Dim, h)
		add(pre+"weights_proj.weight", m.DSA.Heads, h)
	}
	rng = rand.New(rand.NewPCG(19, 42))
	index("layers.2.attention.indexer.")
	if mtp {
		index("mtp_layers.0.attention.indexer.")
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	plan := m.Plan
	if mtp {
		plan = m.PlanMTP
	}
	p, err := plan(cfg, s, 512)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestMistral(t *testing.T) {
	p := mistralFixture(t)
	ref, err := newCPU(p, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer ref.close()
	ids := []int{1, 12, 23, 7, 10, 69}
	eval := func(pos int, ids []int) []float32 {
		logits, err := ref.forward(context.Background(), ids, pos)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(logits)
	}
	want := eval(0, ids)
	eval(0, ids[:3])
	if sample(want, 0, nil) < 0 || !slices.Equal(want, eval(3, ids[3:])) {
		t.Fatal("Mistral split prompt changed logits")
	}
}

func checkMistralDevice(t *testing.T, backend string) {
	t.Helper()
	for _, bits := range []int{0, 8} {
		t.Run(fmt.Sprintf("mistral-dense%d", bits), func(t *testing.T) {
			p := mistralFixture(t)
			opt := Options{Backend: backend, Context: 512, Bits: bits}
			ref, err := newCPU(p, opt)
			if err != nil {
				t.Fatal(err)
			}
			defer ref.close()
			device, err := newGPU(p, opt)
			if err != nil {
				t.Fatal(err)
			}
			defer device.close()
			checkDevice(t, device, ref, config{Config: p.Config}, bits, 1e-3, 32)
			checkPrefix(t, &Engine{cfg: config{M5: new(mistral.Config)}, run: device})
		})
	}
}

func TestMistralDensePacking(t *testing.T) {
	p := mistralFixture(t)
	var r Report
	report(p, &r)
	var total, dense int64
	for _, b := range p.Buffers {
		if b.Packed != nil {
			total += int64(b.Packed.Size())
		} else if b.Name != "" {
			total += b.Tensor.Size
			if b.Bits(8, 0) == 8 {
				if b.Vector || b.Tensor.Shape[0] <= 4 {
					t.Fatalf("packed a control tensor %s", b.Name)
				}
				dense += b.Tensor.Size - b.Tensor.Bytes(8)
			}
		}
	}
	if dense <= 0 || r.WeightBytes4 != total || r.WeightBytes8 != total-dense {
		t.Fatalf("source %d, saving %d, report %+v", total, dense, r)
	}
}

// The routing scores are signed. A negative cutoff with an exact tie
// selects the earliest matching key, even if it is outside the last window.
func TestMistralSparseAttention(t *testing.T) {
	p := &graph.Program{}
	x, keys, weights := p.Alloc(4), p.Alloc(12), p.Alloc(2)
	scores, selected := p.Alloc(6), p.Alloc(3)
	r := &cpuRunner{p: p, values: map[*graph.Buffer][]float32{
		x:       {1, 0, 0, 1},
		keys:    {1, -4, 6, 0, -1, 2, 3, 0, 2, 0, 1, 0},
		weights: {-1, 2}, scores: make([]float32, 6), selected: make([]float32, 3),
	}}
	r.step(*p.Op("m_index", scores, x, keys, weights, 1, 2, 3, 2), 0, 5)
	if got := r.values[scores]; !slices.Equal(got, []float32{-1, -6, 4, -3, -2, -1}) {
		t.Fatal("wrong signed index scores", got)
	}
	choose := p.Op("m_select", selected, scores, nil, nil, 1, 6, 3, 0)
	r.step(*choose, 0, 5)
	if got := r.values[selected]; !slices.Equal(got, []float32{0, 2, 5}) {
		t.Fatal("wrong top three", got)
	}
	// Make the last key tie with key four at the cutoff.
	r.values[scores][5] = -2
	r.step(*choose, 0, 5)
	if got := r.values[selected]; !slices.Equal(got, []float32{0, 2, 4}) {
		t.Fatal("unstable tie", got)
	}
	query, result, values := p.Alloc(1), p.Alloc(1), p.Alloc(6)
	r.values[query], r.values[result], r.values[values] = []float32{1}, make([]float32, 1), []float32{2, 13, 2, 16, 2, 19}
	for _, step := range []*graph.Step{
		p.Op("score", scores, query, values, selected, 1, 1, 1, 1),
		p.Op("softmax", scores, scores, nil, nil, 1, 1, 0, 0),
		p.Op("mix", result, scores, values, selected, 1, 1, 1, 1),
	} {
		step.Window, step.Indirect = 3, step.W != nil
		r.step(*step, 0, 5)
	}
	if got := r.values[result][0]; got != 2 || r.values[scores][0] != float32(1.0/3) {
		t.Fatalf("indirect attention got %v from %v", got, r.values[scores][:3])
	}
}

func TestMistralIndexHistory(t *testing.T) {
	cfg, m, err := mistral.Parse([]byte(`{"hybrid_layer_pattern":"*","max_position_embeddings":1048576,"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6}}`))
	if err != nil || cfg.MaxLen != 1048576 || m.DSA.Top != 2048 || m.DSA.Dim != 128 || m.DSA.Heads != 4 || m.DSA.Epsilon != 1e-6 {
		t.Fatal("invalid indexer configuration", cfg, m, err)
	}
	p := mistralProgram(t, true)
	if p.KVBytesPerToken != 2*(8*128+4*128) {
		t.Fatal("missing index key history", p.KVBytesPerToken)
	}
	pitch := p.Pitches()
	for _, steps := range [][]graph.Step{p.Steps, p.Draft.Steps} {
		found := false
		for _, op := range steps {
			if op.Kind == "m_index" {
				found = true
				if op.MinPosition != op.Stride {
					t.Fatal("wrong dense prefix length")
				}
				if pitch[op.Y] != 0 || pitch[op.W] != 4 || pitch[op.Dst] != 512 {
					t.Fatal("wrong index cache lifetime")
				}
			}
		}
		if !found {
			t.Fatal("no sparse indexer")
		}
	}
	last := p.Draft.Steps[p.Draft.Cache-1]
	if last.Kind != "m_norm" || last.Stride != 128 || last.MinPosition != 0 {
		t.Fatal("MTP cache must include normalized index keys")
	}
}
