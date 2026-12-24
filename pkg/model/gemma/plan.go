// Package gemma implements Gemma 4's dense and mixture-of-experts decoders.
package gemma

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

const MaxBatch = 512

type attention struct {
	Dim     int `json:"head_dim"`
	KVHeads int `json:"num_key_value_heads"`
}

type rotary struct {
	Kind     string  `json:"rope_type"`
	Theta    float64 `json:"rope_theta"`
	Fraction float64 `json:"partial_rotary_factor"`
}

type Config struct {
	NVFP4         bool                 `json:"-"`
	BOS           int                  `json:"bos_token_id"`
	Types         []string             `json:"layer_types"`
	GlobalDim     int                  `json:"global_head_dim"`
	GlobalHeads   int                  `json:"num_global_key_value_heads"`
	PerLayer      map[string]attention `json:"per_layer_config"`
	Window        int                  `json:"sliding_window"`
	SharedKV      int                  `json:"num_kv_shared_layers"`
	SameKV        bool                 `json:"attention_k_eq_v"`
	Bidirectional string               `json:"use_bidirectional_attention"`
	Bias          bool                 `json:"attention_bias"`
	PerLayerInput int                  `json:"hidden_size_per_layer_input"`
	Wide          bool                 `json:"use_double_wide_mlp"`
	Activation    string               `json:"hidden_activation"`
	Cap           float32              `json:"final_logit_softcapping"`
	MoE           bool                 `json:"enable_moe_block"`
	Experts       int                  `json:"num_experts"`
	ExpertWidth   int                  `json:"moe_intermediate_size"`
	TopK          int                  `json:"top_k_experts"`
	Rope          struct {
		Sliding rotary `json:"sliding_attention"`
		Full    rotary `json:"full_attention"`
	} `json:"rope_parameters"`
	// The decision checkpoint extends the embedding and replaces the tied
	// vocabulary projection with a classifier over these extra markers.
	Markers int  `json:"-"`
	Chat    bool `json:"-"`
}

func Parse(raw []byte) (graph.Config, *Config, error) {
	var root struct {
		Text         json.RawMessage      `json:"text_config"`
		EOS          json.RawMessage      `json:"eos_token_id"`
		Quantization *checkpoint.ModelOpt `json:"quantization_config"`
	}
	var c graph.Config
	var g Config
	if err := json.Unmarshal(raw, &root); err != nil {
		return c, nil, err
	}
	if err := json.Unmarshal(root.Text, &c); err != nil {
		return c, nil, fmt.Errorf("gemma4 text_config: %w", err)
	}
	if err := json.Unmarshal(root.Text, &g); err != nil {
		return c, nil, err
	}
	if c.Type != "gemma4_text" || root.Quantization != nil && !root.Quantization.GemmaNVFP4() {
		return c, nil, errors.New("expected floating point or ModelOpt NVFP4 Gemma 4 text weights")
	}
	g.NVFP4 = root.Quantization != nil
	var end []int
	if len(root.EOS) > 0 && root.EOS[0] == '[' {
		if err := json.Unmarshal(root.EOS, &end); err != nil {
			return c, nil, err
		}
	}
	g.Chat = slices.Contains(end, 106)
	c.Type, c.Theta = "gemma4", g.Rope.Sliding.Theta
	return c, &g, nil
}

func (g *Config) layer(c graph.Config, i int) attention {
	// Recent Transformers exports serialize an override per full layer.
	if a, ok := g.PerLayer[fmt.Sprintf("%02d", i)]; ok {
		return a
	}
	if g.Types[i] == "full_attention" {
		return attention{g.GlobalDim, g.GlobalHeads}
	}
	return attention{c.Dim, c.KVHeads}
}

func (g *Config) Validate(c graph.Config) error {
	if len(g.Types) != c.Layers || g.Window <= 0 || g.Window > 1<<20 || g.SharedKV != 0 || !g.SameKV || g.Bias ||
		g.PerLayerInput != 0 || g.Wide || g.Bidirectional != "" && g.Bidirectional != "vision" ||
		g.Activation != "gelu_pytorch_tanh" || !c.Tied || g.BOS < 0 || g.BOS >= c.Vocab || g.Cap <= 0 ||
		g.Rope.Full.Kind != "proportional" || g.Rope.Full.Theta <= 0 || g.Rope.Full.Fraction != .25 ||
		g.Rope.Sliding.Kind != "default" || c.Quantization != nil || c.MaxLen > 1<<20 {
		return errors.New("unsupported Gemma 4 text configuration")
	}
	if g.MoE && (g.Experts < 1 || g.Experts > 512 || g.TopK < 1 || g.TopK > g.Experts || g.ExpertWidth < 1 || g.ExpertWidth > 32768) {
		return errors.New("invalid Gemma 4 expert configuration")
	}
	for i, kind := range g.Types {
		a := g.layer(c, i)
		if kind != "sliding_attention" && kind != "full_attention" || a.Dim <= 0 || a.Dim > 512 || a.Dim%8 != 0 ||
			a.KVHeads <= 0 || c.Heads%a.KVHeads != 0 || a.KVHeads*a.Dim > 16384 {
			return fmt.Errorf("unsupported Gemma 4 attention at layer %d", i)
		}
	}
	return nil
}

func (g *Config) Plan(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	h, f := c.Hidden, c.Intermediate
	p := &graph.Program{Config: c, VisionAttention: g.Bidirectional == "vision" && g.Markers == 0}
	alloc, op := p.Alloc, p.Op
	var err error
	weight := func(name string, shape ...int) *graph.Buffer {
		t := s.Tensors[name]
		count := 1
		for _, n := range shape {
			count *= n
		}
		b := alloc(count)
		b.Name, b.Tensor = name, t
		b.Vector, b.Expert = len(shape) == 1, len(shape) == 3
		if err == nil {
			switch {
			case g.NVFP4 && b.Expert:
				b.Packed, err = s.RoutedNVFP4(name, shape[0], shape[1], shape[2])
			case g.NVFP4 && !g.MoE && len(shape) == 2 && strings.Contains(name, ".mlp."):
				b.Packed, err = s.ModelOptNVFP4(strings.TrimSuffix(name, ".weight"), shape[0], shape[1])
			case !t.Float() && t.StoredBits() == 0 || !slices.Equal(t.Shape, shape) || count > math.MaxUint32:
				err = fmt.Errorf("gemma4 %s: expected floating point %v, got %s %v", name, shape, t.DType, t.Shape)
			}
		}
		return b
	}
	norm := func(dst, x *graph.Buffer, name string) {
		op("rms", dst, x, weight(name+".weight", h), nil, 1, h, 0, graph.RMSPlain)
	}
	project := func(dst, x *graph.Buffer, name string, rows, cols int) {
		op("project", dst, x, nil, weight(name+".weight", rows, cols), rows, cols, 0, 0)
	}
	x, normed, branch := alloc(h), alloc(h), alloc(h)
	score := alloc(c.Heads * limit)
	gate, up := alloc(f), alloc(f)
	var router, chosen, expertIn, expertOut *graph.Buffer
	if g.MoE {
		router, chosen = alloc(g.Experts), alloc(2*g.TopK)
		expertIn, expertOut = alloc(g.TopK*g.ExpertWidth), alloc(h)
	}
	const base = "model.language_model."
	embedding := weight(base+"embed_tokens.weight", c.Vocab, h)
	var fusion *graph.Buffer
	if g.Markers != 0 {
		fusion = weight(base+"embed_tokens.fusion_embedding.weight", g.Markers, h)
		fusion.Vector = true
	}
	scale := float32(math.Sqrt(float64(h)))
	op("embed4", x, nil, fusion, embedding, 1, h, 0, c.Vocab).QueryScale = scale
	// Reuse temporaries by layout. The global heads are wider and have a
	// different K/V pitch from the local heads.
	type scratch struct{ q, k, v, rot, mixed *graph.Buffer }
	buffers := map[attention]scratch{}
	for i, kind := range g.Types {
		prefix := fmt.Sprintf("%slayers.%d.", base, i)
		a := prefix + "self_attn."
		heads := g.layer(c, i)
		d := heads.Dim
		q, kv := c.Heads*d, heads.KVHeads*d
		b, ok := buffers[heads]
		if !ok {
			b = scratch{alloc(q), alloc(kv), alloc(kv), alloc(q), alloc(q)}
			buffers[heads] = b
		}
		window, slots, capacity := 0, 0, limit
		theta, layout := g.Rope.Full.Theta, 8
		if kind == "sliding_attention" {
			theta, layout = g.Rope.Sliding.Theta, 7
			window = g.Window
			capacity = min(limit, window+max(MaxBatch, c.PromptBatch))
			if capacity < limit {
				slots = capacity
			}
			p.Window, p.Slots = window, capacity
			p.WindowBytesPerToken += int64(8 * kv)
		}
		keys, values := alloc(capacity*kv), alloc(capacity*kv)
		if window == 0 {
			keys.KVRows, values.KVRows = limit, limit
		}
		p.KVBytesPerToken += int64(8 * kv)
		norm(normed, x, prefix+"input_layernorm")
		project(b.q, normed, a+"q_proj", q, h)
		project(b.k, normed, a+"k_proj", kv, h)
		// Global K and V share a projection, but only K has a gain and RoPE.
		v := b.k
		if window != 0 {
			v = b.v
			project(v, normed, a+"v_proj", kv, h)
		}
		// Attention uses unit scale. Compensate for the shared score
		// kernel's 1/sqrt(d) once, while normalizing each query.
		qr := op("rope4", b.rot, b.q, weight(a+"q_norm.weight", d), nil, c.Heads, d, 0, layout)
		qr.Theta, qr.QueryScale = theta, float32(math.Sqrt(float64(d)))
		kr := op("rope4", keys, b.k, weight(a+"k_norm.weight", d), nil, heads.KVHeads, d, kv, layout)
		kr.Theta, kr.Slots = theta, slots
		op("rope4", values, v, nil, nil, heads.KVHeads, d, kv, 6).Slots = slots
		sc := op("score", score, b.rot, keys, nil, c.Heads, d, kv, c.Heads/heads.KVHeads)
		sc.Window, sc.Slots = window, slots
		op("softmax", score, score, nil, nil, c.Heads, d, 0, 0).Window = window
		mix := op("mix", b.mixed, score, values, nil, q, d, kv, c.Heads/heads.KVHeads)
		mix.Window, mix.Slots = window, slots
		project(branch, b.mixed, a+"o_proj", h, q)
		norm(branch, branch, prefix+"post_attention_layernorm")
		op("add", x, x, branch, nil, 1, h, 0, 0)

		norm(normed, x, prefix+"pre_feedforward_layernorm")
		project(gate, normed, prefix+"mlp.gate_proj", f, h)
		project(up, normed, prefix+"mlp.up_proj", f, h)
		op("geglu", gate, gate, up, nil, 1, f, 0, 0)
		project(branch, gate, prefix+"mlp.down_proj", h, f)
		if g.MoE {
			norm(branch, branch, prefix+"post_feedforward_layernorm_1")
			n, k, m := g.Experts, g.TopK, g.ExpertWidth
			// Routing uses its own scale on the residual before either MLP.
			op("rms", normed, x, weight(prefix+"router.scale", h), nil, 1, h, 0, graph.RMSPlain).QueryScale = 1 / scale
			route := weight(prefix+"router.proj.weight", n, h)
			route.Keep = true
			op("project", router, normed, nil, route, n, h, 0, 0)
			op("route", chosen, router, weight(prefix+"router.per_expert_scale", n), nil, 1, n, k, 1)
			norm(normed, x, prefix+"pre_feedforward_layernorm_2")
			op("expert_in", expertIn, normed, chosen, weight(prefix+"experts.gate_up_proj", n, 2*m, h), k*m, h, m, 0).GELU = true
			op("expert_out", expertOut, expertIn, chosen, weight(prefix+"experts.down_proj", n, h, m), h, m, h, k)
			norm(expertOut, expertOut, prefix+"post_feedforward_layernorm_2")
			op("add", branch, branch, expertOut, nil, 1, h, 0, 0)
		}
		norm(branch, branch, prefix+"post_feedforward_layernorm")
		op("add", x, x, branch, weight(prefix+"layer_scalar", 1), 1, h, 0, 1)
	}
	p.Output = len(p.Steps)
	norm(normed, x, base+"norm")
	output := embedding
	rows := c.Vocab
	if g.Markers != 0 {
		rows = g.Markers
		output = weight("marker_head.weight", rows, h)
		output.Keep = true
	}
	op("project", alloc(rows), normed, nil, output, rows, h, 0, 0)
	return p, err
}
