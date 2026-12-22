// Package vision runs the checkpoint's bidirectional image encoder and
// projects merged patches into rows of the language model's embedding.
package vision

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

const (
	Gemma   = "gemma4"
	Qwen    = "qwen4_moe"
	Muse    = "muse_glimmer"
	Mistral = "mistral5_nano"
	Inkling = "inkling2_loop"
)

type param = checkpoint.Visual
type linear struct {
	weight, bias param
	in, out      int
}
type norm struct{ gain, bias param }
type block struct {
	n1, n2, post1, post2       norm
	qNorm, kNorm               param
	q, k, v, o, up, gate, down linear
	scale1, scale2             param
	window                     bool
}

type Encoder struct {
	kind                               string
	omni                               bool
	patch, hidden, heads, grid, output int
	epsilon                            float32
	patches                            linear
	positions, class, classPos         param
	stdBias, stdScale                  param
	pre, post                          norm
	layers                             []block
	project                            []linear
	maxWeight, maxBytes                int
}

// New checks metadata only. Text inference remains available if a snapshot
// omits the tower or uses a different vision architecture.
func New(kind string, output int, raw json.RawMessage, s *checkpoint.Snapshot) (*Encoder, error) {
	return newEncoder(kind, output, raw, s, "model.visual.", "model.visual.merger.")
}

// NewOmni uses the Qwen3-VL encoder with Jina's task-specific merger.
func NewOmni(output int, raw json.RawMessage, s *checkpoint.Snapshot, task string) (*Encoder, error) {
	return newEncoder(Qwen, output, raw, s, "visual.", "mergers."+task+".")
}

func newEncoder(kind string, output int, raw json.RawMessage, s *checkpoint.Snapshot, visual, merger string) (*Encoder, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var c struct {
		Hidden       int      `json:"hidden_size"`
		MLP          int      `json:"intermediate_size"`
		Heads        int      `json:"num_attention_heads"`
		Layers       int      `json:"num_hidden_layers"`
		Types        []string `json:"layer_types"`
		Patch        int      `json:"patch_size"`
		Temporal     int      `json:"temporal_patch_size"`
		Merge        int      `json:"spatial_merge_size"`
		Depth        int      `json:"depth"`
		QHeads       int      `json:"num_heads"`
		Positions    int      `json:"num_position_embeddings"`
		DeepStack    []int    `json:"deepstack_visual_indexes"`
		Height       int      `json:"pos_emb_height"`
		Width        int      `json:"pos_emb_width"`
		MuseMerge    int      `json:"merge_size"`
		MuseTime     int      `json:"patch_temporal"`
		Native       int      `json:"native_patch_size"`
		Adapter      int      `json:"adapter_merge_size"`
		Grid         int      `json:"posemb_grid_size"`
		Projection   int      `json:"projection_hidden_dim"`
		Ratio        float64  `json:"mlp_ratio"`
		Pool         int      `json:"pooling_kernel_size"`
		PositionSize int      `json:"position_embedding_size"`
		Epsilon      float32  `json:"rms_norm_eps"`
		Dim          int      `json:"head_dim"`
		KVHeads      int      `json:"num_key_value_heads"`
		Clipped      bool     `json:"use_clipped_linears"`
		Standard     bool     `json:"standardize"`
		Rope         struct {
			Theta float64 `json:"rope_theta"`
		} `json:"rope_parameters"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	e := &Encoder{kind: kind, output: output, hidden: c.Hidden, epsilon: 1e-5}
	switch kind {
	case Gemma:
		c.Merge, e.grid, e.epsilon = c.Pool, c.PositionSize, c.Epsilon
		if c.Heads != c.KVHeads || c.Dim*c.Heads != c.Hidden || c.Dim > 128 || c.Clipped || !c.Standard || c.Epsilon <= 0 || c.Rope.Theta != 100 || e.grid < 840 || e.grid > 16384 {
			return nil, fmt.Errorf("unsupported Gemma 4 vision layout")
		}
	case Qwen:
		e.omni = visual == "visual."
		c.Heads, c.Layers = c.QHeads, c.Depth
		e.grid = int(math.Sqrt(float64(max(0, c.Positions))))
		e.epsilon = 1e-6
		if e.grid*e.grid != c.Positions || len(c.DeepStack) > 0 || c.Temporal != 2 {
			return nil, fmt.Errorf("unsupported Qwen vision layout")
		}
	case Muse:
		c.Merge, e.grid = c.MuseMerge, c.Height
		if c.Width != c.Height || c.MuseTime != 2 || len(c.Types) != c.Layers {
			return nil, fmt.Errorf("unsupported Muse vision layout")
		}
	case Inkling:
		c.Merge, c.Patch, e.grid = c.Adapter, c.Native, c.Grid
		c.MLP = int(float64(c.Hidden) * c.Ratio)
		if c.Projection < 1 || c.Projection > 16384 {
			return nil, fmt.Errorf("invalid Inkling projector")
		}
	case Mistral:
		if c.Patch != 14 {
			return nil, fmt.Errorf("unsupported Mistral patch size")
		}
	default:
		return nil, fmt.Errorf("unsupported vision model %q", kind)
	}
	h, m := c.Hidden, c.MLP
	if h < 1 || h > 4096 || c.Heads < 1 || c.Heads > 128 || h%(4*c.Heads) != 0 || m < 1 || m > 16384 ||
		c.Layers < 1 || c.Layers > 128 || c.Merge != e.mergeSize() || c.Patch < 1 || c.Patch > 32 ||
		(kind != Mistral && kind != Gemma && (e.grid < 1 || e.grid > 128)) {
		return nil, fmt.Errorf("invalid %s vision dimensions", kind)
	}
	e.patch, e.heads = c.Patch, c.Heads
	var err error
	bind := func(w param, problem error) param {
		if err == nil {
			err = problem
		}
		e.maxBytes = max(e.maxBytes, w.Bytes())
		e.maxWeight = max(e.maxWeight, w.Count)
		return w
	}
	get := func(name string, shape ...int) param { return bind(s.Visual(name, shape...)) }
	dense := func(name string, in, out int, bias bool) linear {
		l := linear{in: in, out: out, weight: bind(s.VisionMatrix(name, out, in))}
		if bias {
			l.bias = get(name+".bias", out)
		}
		return l
	}
	ln := func(name string) norm {
		n := norm{gain: get(name+".weight", h)}
		if kind != Mistral && kind != Gemma {
			n.bias = get(name+".bias", h)
		}
		return n
	}
	p := c.Patch
	switch kind {
	case Gemma:
		const base = "model.vision_tower."
		e.patches = dense(base+"patch_embedder.input_proj", 3*p*p, h, false)
		e.positions = get(base+"patch_embedder.position_embedding_table", 2, e.grid, h)
		e.stdBias, e.stdScale = get(base+"std_bias", h), get(base+"std_scale", h)
		e.project = []linear{dense("model.embed_vision.embedding_projection", h, output, false)}
	case Qwen:
		e.patches = linear{get(visual+"patch_embed.proj.weight", h, 3, 2, p, p), get(visual+"patch_embed.proj.bias", h), 6 * p * p, h}
		e.positions = get(visual+"pos_embed.weight", c.Positions, h)
		e.post = ln(merger + "norm")
		e.project = []linear{dense(merger+"linear_fc1", 4*h, 4*h, true), dense(merger+"linear_fc2", 4*h, output, true)}
	case Muse:
		e.patches = dense("model.vision_tower.patch_embedder.patch_embedding", 6*p*p, h, false)
		e.positions = get("model.vision_tower.patch_embedder.position_embedding_table.weight", e.grid*e.grid, h)
		e.pre, e.post = ln("model.vision_tower.ln_pre"), ln("model.vision_tower.ln_post")
		e.project = []linear{dense("model.vision_adapter.fc1", 4*h, 4096, false), dense("model.vision_adapter.fc2", 4096, 4096, false), dense("model.vision_projection", 4096, output, false)}
	case Inkling:
		const base = "model.visual.backbone.embeddings."
		e.patches = dense(base+"patch_embedding", 3*p*p, h, false)
		e.positions = get(base+"position_embedding", e.grid*e.grid, h)
		e.class, e.classPos = get(base+"class_embedding", h), get(base+"cls_position_embedding", h)
		e.pre = ln("model.visual.backbone.ln_pre")
		e.project = []linear{dense("model.visual.proj_in", 4*h, c.Projection, false), dense("model.visual.proj_out", c.Projection, output, false)}
	case Mistral:
		e.patches = linear{weight: get("vision_encoder.patch_conv.weight", h, 3, p, p), in: 3 * p * p, out: h}
		e.pre, e.post = ln("vision_encoder.ln_pre"), ln("pre_mm_projector_norm")
		e.project = []linear{dense("patch_merger.merging_layer", 4*h, h, false), dense("vision_language_adapter.w_in", h, output, false), dense("vision_language_adapter.w_out", output, output, false)}
	}
	for i := range c.Layers {
		var b block
		switch kind {
		case Gemma:
			base := fmt.Sprintf("model.vision_tower.encoder.layers.%d.", i)
			attn := base + "self_attn."
			b.n1, b.post1 = ln(base+"input_layernorm"), ln(base+"post_attention_layernorm")
			b.n2, b.post2 = ln(base+"pre_feedforward_layernorm"), ln(base+"post_feedforward_layernorm")
			b.qNorm, b.kNorm = get(attn+"q_norm.weight", c.Dim), get(attn+"k_norm.weight", c.Dim)
			b.q = dense(attn+"q_proj.linear", h, h, false)
			b.k = dense(attn+"k_proj.linear", h, h, false)
			b.v = dense(attn+"v_proj.linear", h, h, false)
			b.o = dense(attn+"o_proj.linear", h, h, false)
			b.gate = dense(base+"mlp.gate_proj.linear", h, m, false)
			b.up = dense(base+"mlp.up_proj.linear", h, m, false)
			b.down = dense(base+"mlp.down_proj.linear", m, h, false)
		case Qwen:
			base := fmt.Sprintf("%sblocks.%d.", visual, i)
			b.n1, b.n2 = ln(base+"norm1"), ln(base+"norm2")
			b.q = dense(base+"attn.qkv", h, 3*h, true)
			b.o = dense(base+"attn.proj", h, h, true)
			b.up, b.down = dense(base+"mlp.linear_fc1", h, m, true), dense(base+"mlp.linear_fc2", m, h, true)
		case Muse, Inkling:
			base := fmt.Sprintf("model.vision_tower.layers.%d.", i)
			attn := "attn."
			if kind == Muse {
				b.window = c.Types[i] == "window_attention"
				if !b.window && c.Types[i] != "full_attention" {
					return nil, fmt.Errorf("unsupported Muse attention %q", c.Types[i])
				}
				b.n1, b.n2 = ln(base+"norm1"), ln(base+"norm2")
				b.o = dense(base+"attn.proj", h, h, true)
				b.up, b.down = dense(base+"mlp.fc1", h, m, true), dense(base+"mlp.fc2", m, h, true)
			} else {
				base = fmt.Sprintf("model.visual.backbone.layers.%d.", i)
				attn = "self_attn."
				b.n1, b.n2 = ln(base+"ln_1"), ln(base+"ln_2")
				b.scale1, b.scale2 = get(base+"ls_1.gamma", h), get(base+"ls_2.gamma", h)
				b.o = dense(base+"self_attn.out_proj", h, h, true)
				b.up, b.down = dense(base+"mlp.c_fc", h, m, true), dense(base+"mlp.c_proj", m, h, true)
			}
			b.q = dense(base+attn+"q_proj", h, h, true)
			b.k = dense(base+attn+"k_proj", h, h, true)
			b.v = dense(base+attn+"v_proj", h, h, true)
		case Mistral:
			base := fmt.Sprintf("vision_encoder.transformer.layers.%d.", i)
			b.n1, b.n2 = ln(base+"attention_norm"), ln(base+"ffn_norm")
			b.q = dense(base+"attention.wq", h, h, false)
			b.k = dense(base+"attention.wk", h, h, false)
			b.v = dense(base+"attention.wv", h, h, false)
			b.o = dense(base+"attention.wo", h, h, false)
			b.gate = dense(base+"feed_forward.w1", h, m, false)
			b.up, b.down = dense(base+"feed_forward.w3", h, m, false), dense(base+"feed_forward.w2", m, h, false)
		}
		e.layers = append(e.layers, b)
	}
	if err != nil {
		return nil, err
	}
	return e, nil
}

func (e *Encoder) Video() bool {
	return e != nil && (e.kind == Qwen || e.kind == Muse || e.kind == Gemma)
}

func (e *Encoder) mergeSize() int {
	if e.kind == Gemma {
		return 3
	}
	return 2
}
