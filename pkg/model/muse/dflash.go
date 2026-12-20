package muse

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// The assistant has its own five-layer transformer. Only the embedding
// and language model head come from the associated target checkpoint.
type assistant struct {
	snapshot      *checkpoint.Snapshot
	nv            bool
	Architectures []string `json:"architectures"`
	Hidden        int      `json:"hidden_size"`
	FF            int      `json:"intermediate_size"`
	Heads         int      `json:"num_attention_heads"`
	KV            int      `json:"num_key_value_heads"`
	Dim           int      `json:"head_dim"`
	Vocab         int      `json:"vocab_size"`
	Layers        int      `json:"num_hidden_layers"`
	TargetLayers  int      `json:"num_target_layers"`
	Epsilon       float32  `json:"rms_norm_eps"`
	Causal        bool     `json:"is_causal"`
	Bias          bool     `json:"attention_bias"`
	Activation    string   `json:"hidden_act"`
	Tied          bool     `json:"tie_word_embeddings"`
	Window        int      `json:"sliding_window"`
	MaxLen        int      `json:"max_position_embeddings"`
	Types         []string `json:"layer_types"`
	Rope          struct {
		Theta float64 `json:"rope_theta"`
		Kind  string  `json:"rope_type"`
	} `json:"rope_parameters"`
	Quant struct {
		Method string `json:"quant_method"`
		Bits   int    `json:"bits"`
		Format string `json:"format"`
		Algo   string `json:"quant_algo"`
		Group  int    `json:"group_size"`
	} `json:"quantization_config"`
	DFlash struct {
		Block   int   `json:"block_size"`
		Mask    int   `json:"mask_token_id"`
		Targets []int `json:"target_layer_ids"`
		Kernel  int   `json:"conv_kernel_size"`
		Group   int   `json:"conv_group_size"`
		Rank    int   `json:"selector_rank"`
		Top     int   `json:"selector_top_k"`
	} `json:"dflash_config"`
}

// PlanDFlash2 validates the pair before allocating any GPU memory.
func (m *Config) PlanDFlash2(c graph.Config, s *checkpoint.Snapshot, limit int, dir string) (*graph.Program, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	a := assistant{nv: m.NVFP4}
	a.DFlash.Mask = -1
	if err = json.Unmarshal(data, &a); err != nil {
		return nil, err
	}
	if a.nv {
		if a.Quant.Method != "modelopt" || a.Quant.Algo != "W4A16_NVFP4" || a.Quant.Group != 16 {
			return nil, fmt.Errorf("NVFP4 target requires the NVFP4 DFlash-2 assistant")
		}
	} else if a.Quant.Method != checkpoint.FractionalType || a.Quant.Group != 256 || a.Quant.Bits != 4 || a.Quant.Format != "packed" {
		return nil, fmt.Errorf("INT4 target requires the INT4 DFlash-2 assistant")
	}
	d := a.DFlash
	if !slices.Equal(a.Architectures, []string{"DFlash2DraftModel"}) || a.Hidden != c.Hidden || a.Vocab != c.Vocab ||
		a.TargetLayers != c.Layers || a.Layers < 1 || a.Layers > c.Layers || len(a.Types) != a.Layers || a.Causal || a.Bias || a.Tied || a.Activation != "silu" ||
		a.FF != c.Intermediate || a.Heads <= 0 || a.Heads > 512 || a.KV <= 0 || a.Heads%a.KV != 0 || a.Dim != 128 || a.Rope.Theta != c.Theta || a.Epsilon <= 0 ||
		a.Rope.Kind != "default" || a.Window != m.Window || a.MaxLen < limit ||
		d.Block != 16 || d.Mask < 0 || d.Mask >= c.Vocab || d.Rank != 256 || d.Top != 16 ||
		d.Kernel != 2 || d.Group != 16 || c.Vocab < d.Top*(d.Top+1) || len(d.Targets) == 0 || len(d.Targets) > c.Layers {
		return nil, fmt.Errorf("incompatible Muse DFlash-2 assistant configuration")
	}
	for i, idx := range d.Targets {
		if idx < 0 || idx >= c.Layers || (i > 0 && idx <= d.Targets[i-1]) {
			return nil, fmt.Errorf("invalid DFlash-2 target layer %d", idx)
		}
	}
	for _, kind := range a.Types {
		if kind != "sliding_attention" {
			return nil, fmt.Errorf("unsupported DFlash-2 layer %q", kind)
		}
	}
	a.snapshot, err = checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	return m.plan(c, s, limit, &a)
}

func (a *assistant) attach(p *graph.Program, limit, slots int, features, embedding, head *graph.Buffer) error {
	h, f, d := a.Hidden, a.FF, a.Dim
	q, kv := a.Heads*d, a.KV*d
	groups := h / a.DFlash.Group
	alloc, op := p.Alloc, p.Op
	var err error
	raw := func(name string, vector bool, shape ...int) *graph.Buffer {
		t := a.snapshot.Tensors[name]
		if err == nil && (t.DType != "BF16" || !slices.Equal(t.Shape, shape)) {
			err = fmt.Errorf("assistant %s: expected BF16 %v, got %s %v", name, shape, t.DType, t.Shape)
		}
		size := 1
		for _, n := range shape {
			size *= n
		}
		b := alloc(size)
		b.Name, b.Keep, b.Vector, b.Tensor = "assistant."+name, true, vector, t
		return b
	}
	matrix := func(name string, rows, cols int) *graph.Buffer {
		b := alloc(rows * cols)
		b.Name = "assistant." + name
		if err == nil {
			if a.nv {
				b.Packed, err = a.snapshot.NVFP4(name, rows, cols)
			} else {
				b.Packed, err = a.snapshot.Fractional(name, rows, cols)
			}
		}
		return b
	}
	project := func(dst, x, w *graph.Buffer, rows, cols int) {
		op("project", dst, x, nil, w, rows, cols, 0, 0)
	}
	norm := func(dst, x *graph.Buffer, name string) {
		op("rms", dst, x, raw(name+".weight", true, h), nil, 1, h, 0, graph.RMSPlain).Epsilon = a.Epsilon
	}
	// Inject only the new target rows. Later speculative rows overwrite
	// the same ring slots and can be discarded by rewinding the cursor.
	fused := alloc(h)
	project(fused, features, matrix("fc", h, features.N), h, features.N)
	norm(fused, fused, "hidden_norm")
	key := alloc(kv)
	type layerKV struct{ keys, values, k, v, gain *graph.Buffer }
	cache := make([]layerKV, a.Layers)
	inject := func(l layerKV, x *graph.Buffer) {
		project(key, x, l.k, kv, h)
		op("project", l.values, x, nil, l.v, kv, h, kv, 0).Slots = slots
		rot := op("rope4", l.keys, key, l.gain, nil, a.KV, d, kv, 7)
		rot.Slots, rot.Epsilon = slots, a.Epsilon
	}
	for i := range cache {
		name := fmt.Sprintf("layers.%d.self_attn.", i)
		cache[i] = layerKV{alloc(slots * kv), alloc(slots * kv), matrix(name+"k_proj", kv, h), matrix(name+"v_proj", kv, h), raw(name+"k_norm.weight", true, d)}
		inject(cache[i], fused)
	}

	// Build the noncausal masked block as a separate command list with
	// the very same K/V bindings used for target feature injection.
	target := p.Steps
	p.Steps = nil
	x, normed, conv, branch := alloc(h), alloc(h), alloc(h), alloc(h)
	coeff := alloc(4 * groups)
	query, rot, mixed := alloc(q), alloc(q), alloc(q)
	score := alloc(a.Heads * min(limit, a.Window))
	ff, up := alloc(f), alloc(f)
	convolve := func(name string, body func()) {
		base := raw(name+".base_kernel", true, 2, 2, h)
		project(coeff, normed, raw(name+".kernel_projection.weight", false, 4*groups, h), 4*groups, h)
		op("dflash_conv", conv, normed, coeff, base, 1, h, 0, 0)
		body()
		op("dflash_conv", conv, branch, coeff, base, 1, h, 0, 1)
		op("add", x, x, conv, nil, 1, h, 0, 0)
	}
	op("embed4", x, nil, nil, embedding, 1, h, 0, 0)
	for i, l := range cache {
		pre := fmt.Sprintf("layers.%d.", i)
		norm(normed, x, pre+"input_layernorm")
		convolve(pre+"attention_conv", func() {
			attn := pre + "self_attn."
			project(query, conv, matrix(attn+"q_proj", q, h), q, h)
			inject(l, conv)
			op("rope4", rot, query, raw(attn+"q_norm.weight", true, d), nil, a.Heads, d, 0, 7).Epsilon = a.Epsilon
			op("score", score, rot, l.keys, nil, a.Heads, d, kv, a.Heads/a.KV)
			op("softmax", score, score, nil, nil, a.Heads, d, 0, 0)
			op("mix", mixed, score, l.values, nil, q, d, kv, a.Heads/a.KV)
			for j := len(p.Steps) - 3; j < len(p.Steps); j++ {
				step := &p.Steps[j]
				step.Bidirectional, step.Window, step.Slots = true, a.Window, slots
			}
			project(branch, mixed, matrix(attn+"o_proj", h, q), h, q)
		})
		norm(normed, x, pre+"post_attention_layernorm")
		convolve(pre+"mlp_conv", func() {
			project(ff, conv, matrix(pre+"mlp.gate_proj", f, h), f, h)
			project(up, conv, matrix(pre+"mlp.up_proj", f, h), f, h)
			op("gate", ff, ff, up, nil, 1, f, 0, 0)
			project(branch, ff, matrix(pre+"mlp.down_proj", h, f), h, f)
		})
	}
	norm(normed, x, "norm")
	logits := alloc(a.Vocab)
	project(logits, normed, head, a.Vocab, h)
	// Merge the top 16 of each vocabulary partition until a single
	// shortlist remains. Row zero supplies the fixed predecessor.
	top, rank := a.DFlash.Top, a.DFlash.Rank
	short, n, paired := logits, a.Vocab, 0
	for n > top {
		parts := (n + 511) / 512
		next := alloc(parts * top * 2)
		op("dflash_top", next, short, nil, nil, parts, n, top, paired)
		short, n, paired = next, parts*top, 1
	}
	hidden, codes := alloc(rank), alloc(rank*top)
	project(hidden, normed, raw("candidate_selector.hidden_projection.weight", false, rank, h), rank, h)
	op("dflash_codes", codes, short, hidden, raw("candidate_selector.predecessor_codebook", false, a.Vocab, rank), top, rank, 0, 0)
	op("dflash_edges", alloc(top*top+top), codes, short, raw("candidate_selector.successor_codebook", false, a.Vocab, rank), top*top, rank, top, 0)
	p.Draft = &graph.Draft{Steps: p.Steps, Block: a.DFlash.Block, Mask: a.DFlash.Mask}
	p.Steps = target
	return err
}
