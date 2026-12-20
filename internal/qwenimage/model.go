// Package qwenimage runs the text-to-image path of Qwen-Image-2.1 and Turbo.
package qwenimage

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

const (
	Architecture = "QwenImage21Pipeline"
	scale        = 16
)

type Model struct {
	Device          Device
	Shards, Tensors int
	SourceBytes     int64

	dir       string
	sigmas    []float64
	scheduler scheduler
	text      textConfig
	dit       transformerConfig
	vae       decoderConfig

	embedding                   checkpoint.Tensor
	language, diffusion         []block
	textNorm                    checkpoint.Visual
	textIn, textOut             linear
	timeIn, timeOut, modulation linear
	imageIn, normOut, imageOut  linear
	decoder                     decoder
	maxElements, maxBytes       int
}

type textConfig struct {
	Type    string  `json:"model_type"`
	Vocab   int     `json:"vocab_size"`
	Hidden  int     `json:"hidden_size"`
	MLP     int     `json:"intermediate_size"`
	Heads   int     `json:"num_attention_heads"`
	KVHeads int     `json:"num_key_value_heads"`
	Dim     int     `json:"head_dim"`
	Layers  int     `json:"num_hidden_layers"`
	Theta   float64 `json:"rope_theta"`
	Epsilon float32 `json:"rms_norm_eps"`
}

type transformerConfig struct {
	Class   string  `json:"_class_name"`
	Context int     `json:"context_in_dim"`
	In      int     `json:"in_channels"`
	Out     int     `json:"out_channels"`
	Patch   int     `json:"patch_size"`
	Heads   int     `json:"num_attention_heads"`
	Dim     int     `json:"attention_head_dim"`
	Layers  int     `json:"num_layers"`
	MLP     int     `json:"mlp_ratio"`
	Axes    []int   `json:"axes_dims_rope"`
	Causal  bool    `json:"causal_condition"`
	Epsilon float32 `json:"eps"`
}

type decoderConfig struct {
	Class    string    `json:"_class_name"`
	Base     int       `json:"decoder_base_dim"`
	Mult     []int     `json:"dim_mult"`
	Residual bool      `json:"is_residual"`
	Blocks   int       `json:"num_res_blocks"`
	Out      int       `json:"out_channels"`
	Spatial  int       `json:"scale_factor_spatial"`
	Temporal []bool    `json:"temperal_downsample"`
	Channels int       `json:"z_dim"`
	Mean     []float32 `json:"latents_mean"`
	Std      []float32 `json:"latents_std"`
}

func readJSON(dir, name string, dst any) error {
	data, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// Open reads the configurations and checks the complete inference graph against
// the safetensors headers before any weight payloads are read.
func Open(dir string) (*Model, error) {
	var index struct {
		Class  string    `json:"_class_name"`
		Sigmas []float64 `json:"sample_sigmas"`
	}
	if err := readJSON(dir, "model_index.json", &index); err != nil {
		return nil, err
	}
	if index.Class != Architecture {
		return nil, fmt.Errorf("expected %s, found %q", Architecture, index.Class)
	}
	m := &Model{dir: dir, sigmas: index.Sigmas}
	var encoder struct {
		Text textConfig `json:"text_config"`
	}
	for name, dst := range map[string]any{
		"text_encoder/config.json":        &encoder,
		"transformer/config.json":         &m.dit,
		"vae/config.json":                 &m.vae,
		"scheduler/scheduler_config.json": &m.scheduler,
	} {
		if err := readJSON(dir, name, dst); err != nil {
			return nil, err
		}
	}
	m.text = encoder.Text
	t, d, v := m.text, m.dit, m.vae
	if t.Type != "qwen3_vl_text" || t.Vocab < 256 || t.Vocab > 151936 ||
		t.Heads < 1 || t.Heads > 32 || t.KVHeads < 1 || t.Heads%t.KVHeads != 0 ||
		t.Dim <= 0 || t.Dim > 128 || t.Dim%2 != 0 || t.Hidden != t.Heads*t.Dim ||
		t.Layers < 1 || t.Layers > 36 || t.MLP < 1 || t.MLP > 12288 ||
		t.Theta <= 0 || t.Epsilon <= 0 {
		return nil, fmt.Errorf("unsupported Qwen-Image text encoder configuration")
	}
	if d.Class != "QwenImage21Transformer2DModel" || !d.Causal || d.Context != t.Hidden ||
		d.Patch != 1 || d.Heads < 1 || d.Heads > 32 || d.Layers < 1 || d.Layers > 32 ||
		d.MLP != 3 || d.Epsilon <= 0 || d.Dim != 128 ||
		!slices.Equal(d.Axes, []int{16, 56, 56}) || d.In != 64 || d.Out != 64 {
		return nil, fmt.Errorf("unsupported Qwen-Image transformer configuration")
	}
	if v.Class != "AutoencoderKLQwenImage21" || v.Base < 1 || v.Base > 144 ||
		v.Channels != d.In || v.Out != 4 || v.Spatial != scale || !v.Residual || v.Blocks != 2 ||
		!slices.Equal(v.Mult, []int{1, 2, 4, 8, 8}) ||
		!slices.Equal(v.Temporal, []bool{false, true, true, true}) ||
		len(v.Mean) != v.Channels || len(v.Std) != v.Channels {
		return nil, fmt.Errorf("unsupported Qwen-Image VAE configuration")
	}
	if _, err := m.schedule(256, 0); err != nil {
		return nil, err
	}
	for _, name := range []string{"text_encoder", "transformer", "vae"} {
		s, err := checkpoint.Open(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		m.Shards += s.Shards
		m.Tensors += len(s.Tensors)
		m.SourceBytes += s.Size
		get := func(key string, shape ...int) checkpoint.Visual {
			if err != nil {
				return checkpoint.Visual{}
			}
			var p checkpoint.Visual
			p, err = s.Visual(key, shape...)
			m.maxElements = max(m.maxElements, p.Count)
			m.maxBytes = max(m.maxBytes, p.Bytes())
			return p
		}
		switch name {
		case "text_encoder":
			const embed = "model.language_model.embed_tokens.weight"
			if _, err = s.Visual(embed, t.Vocab, t.Hidden); err != nil {
				return nil, err
			}
			m.embedding = s.Tensors[embed]
			m.bindText(get)
		case "transformer":
			m.bindTransformer(get)
		case "vae":
			m.bindDecoder(get)
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return m, nil
}

type lookup func(string, ...int) checkpoint.Visual
type linear struct {
	weight  checkpoint.Visual
	in, out int
}

func (get lookup) matrix(name string, in, out int) linear {
	return linear{get(name+".weight", out, in), in, out}
}

type block struct {
	q, k, v, o, gate, up, down        linear
	qNorm, kNorm, inputNorm, postNorm checkpoint.Visual
}

func (m *Model) bindText(get lookup) {
	t := m.text
	h, kv := t.Hidden, t.KVHeads*t.Dim
	for i := range t.Layers {
		p := fmt.Sprintf("model.language_model.layers.%d.", i)
		a := p + "self_attn."
		m.language = append(m.language, block{
			inputNorm: get(p+"input_layernorm.weight", h),
			postNorm:  get(p+"post_attention_layernorm.weight", h),
			q:         get.matrix(a+"q_proj", h, h),
			k:         get.matrix(a+"k_proj", h, kv),
			v:         get.matrix(a+"v_proj", h, kv),
			o:         get.matrix(a+"o_proj", h, h),
			qNorm:     get(a+"q_norm.weight", t.Dim),
			kNorm:     get(a+"k_norm.weight", t.Dim),
			gate:      get.matrix(p+"mlp.gate_proj", h, t.MLP),
			up:        get.matrix(p+"mlp.up_proj", h, t.MLP),
			down:      get.matrix(p+"mlp.down_proj", t.MLP, h),
		})
	}
}

func (m *Model) bindTransformer(get lookup) {
	d := m.dit
	h := d.Heads * d.Dim
	m.textNorm = get("txt_in.text_norm.weight", d.Context)
	m.textIn = get.matrix("txt_in.in_layer", d.Context, h)
	m.textOut = get.matrix("txt_in.out_layer", h, h)
	m.timeIn = get.matrix("time_text_embed.timestep_embedder.linear_1", 256, h)
	m.timeOut = get.matrix("time_text_embed.timestep_embedder.linear_2", h, h)
	m.modulation = get.matrix("modulation.1", h, 4*h)
	m.imageIn = get.matrix("img_in", d.In, h)
	m.normOut = get.matrix("norm_out.linear", h, h)
	m.imageOut = get.matrix("proj_out", h, d.Out)
	for i := range d.Layers {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		a := p + "attn."
		m.diffusion = append(m.diffusion, block{
			q:     get.matrix(a+"to_q", h, h),
			k:     get.matrix(a+"to_k", h, h),
			v:     get.matrix(a+"to_v", h, h),
			o:     get.matrix(a+"to_out.0", h, h),
			qNorm: get(a+"norm_q.weight", d.Dim),
			kNorm: get(a+"norm_k.weight", d.Dim),
			gate:  get.matrix(p+"img_mlp.gate_layer", h, d.MLP*h),
			up:    get.matrix(p+"img_mlp.proj", h, d.MLP*h),
			down:  get.matrix(p+"img_mlp.out", d.MLP*h, h),
		})
	}
}
