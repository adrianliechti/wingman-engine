// Package clipstral embeds text, images and video with Mistral Multimodal Embed.
package clipstral

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

const Architecture = "mistral_contrastive"
const videoFrames = 16

type config struct {
	Type         string  `json:"model_type"`
	Vocab        int     `json:"text_vocab_size"`
	Text         int     `json:"text_dim"`
	TextLayers   int     `json:"text_num_hidden_layers"`
	TextHeads    int     `json:"text_num_attention_heads"`
	TextHead     int     `json:"text_head_dim"`
	TextMLP      int     `json:"text_intermediate_size"`
	TextTheta    float64 `json:"text_rope_theta"`
	TextEps      float32 `json:"text_norm_eps"`
	EOS          int     `json:"eos_token_id"`
	Vision       int     `json:"vision_dim"`
	VisionLayers int     `json:"vision_num_hidden_layers"`
	VisionHeads  int     `json:"vision_num_attention_heads"`
	VisionHead   int     `json:"vision_head_dim"`
	VisionMLP    int     `json:"vision_intermediate_size"`
	VisionTheta  float64 `json:"vision_rope_theta"`
	VisionEps    float32 `json:"vision_norm_eps"`
	Channels     int     `json:"num_channels"`
	Patch        int     `json:"patch_size"`
	Merge        int     `json:"spatial_merge_size"`
	PreNorm      bool    `json:"ln_pre"`
	TimeLayers   int     `json:"temporal_num_hidden_layers"`
	TimeHeads    int     `json:"temporal_num_attention_heads"`
	TimeMLP      int     `json:"temporal_mlp_ratio"`
	TimeTheta    float64 `json:"temporal_rope_theta"`
	Projection   int     `json:"projection_dim"`
}

func (c config) validate() error {
	tower := func(h, layers, heads, dim, mlp int) bool {
		return h > 0 && h <= 4096 && layers > 0 && layers <= 128 && heads > 0 && heads <= 128 &&
			dim > 0 && dim <= 128 && dim%4 == 0 && dim*heads == h && mlp > 0 && mlp <= 16384
	}
	if c.Type != Architecture || c.Vocab < 256 || c.Vocab > 1<<20 || c.EOS < 0 || c.EOS >= c.Vocab ||
		!tower(c.Text, c.TextLayers, c.TextHeads, c.TextHead, c.TextMLP) || c.TextTheta <= 0 || c.TextEps <= 0 ||
		!tower(c.Vision, c.VisionLayers, c.VisionHeads, c.VisionHead, c.VisionMLP) || c.VisionEps <= 0 || c.VisionTheta != 10000 ||
		c.Channels != 3 || c.Patch != 14 || c.Merge != 2 || !c.PreNorm ||
		c.TimeTheta <= 0 || c.TimeHeads <= 0 || c.TimeMLP < 1 || c.TimeMLP > 16 ||
		!tower(c.Vision, c.TimeLayers, c.TimeHeads, c.Vision/c.TimeHeads, c.TimeMLP*c.Vision) ||
		c.Projection < 1 || c.Projection > 4096 {
		return fmt.Errorf("unsupported Mistral Multimodal Embed configuration")
	}
	return nil
}

type Device interface {
	SetContext(context.Context)
	Project(dst, x []float32, w checkpoint.Visual, in, out int) error
	Close()
}

type Model struct {
	Device                             Device
	Weights                            checkpoint.FloatCache
	SourceBytes                        int64
	Shards, Tensors, Limit, Dimensions int

	cfg                                config
	imageSize, videoSize               int
	tok                                *tokenizer.BPE
	embedding                          checkpoint.Tensor
	text, temporal                     vision.Tower
	visual                             *vision.Encoder
	textNorm, visualNorm, temporalNorm vision.Norm
	textProject, visualProject         vision.Linear
}

func read(dir, file string, v any) error {
	b, err := os.ReadFile(filepath.Join(dir, file))
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

// Open binds all three towers by name and shape without reading their weights.
func Open(dir string) (*Model, error) {
	var c config
	if err := read(dir, "config.json", &c); err != nil {
		return nil, err
	}
	if err := c.validate(); err != nil {
		return nil, err
	}
	var image struct {
		Size      int
		Transform string
		Area      bool `json:"use_cv2_resize"`
	}
	var proc struct {
		Video struct {
			Frames int `json:"num_frames"`
			Size   struct {
				Edge int `json:"longest_edge"`
			}
		} `json:"video_processor"`
	}
	if err := read(dir, "preprocessor_config.json", &image); err != nil {
		return nil, err
	}
	if err := read(dir, "processor_config.json", &proc); err != nil {
		return nil, err
	}
	if image.Transform != "keep_ratio" || !image.Area || image.Size < 1 || image.Size > 1540 ||
		proc.Video.Size.Edge < 1 || proc.Video.Size.Edge > 448 || proc.Video.Frames != videoFrames {
		return nil, fmt.Errorf("unsupported Clipstral image or video processor")
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: c, Dimensions: c.Projection, imageSize: image.Size, videoSize: proc.Video.Size.Edge,
		SourceBytes: s.Size, Shards: s.Shards, Tensors: len(s.Tensors)}
	// Token rows are fetched directly. Keep the remaining CPU weights for
	// the next clip, even when a batch crosses the image tile boundary.
	m.Weights.MaxBytes = 4 << 30
	get := func(name string, shape ...int) (v checkpoint.Visual) {
		if err == nil {
			v, err = s.Visual(name, shape...)
		}
		return v
	}
	linear := func(name string, in, out int, bias bool) vision.Linear {
		l := vision.Linear{Weight: get(name+".weight", out, in), In: in, Out: out}
		if bias {
			l.Bias = get(name+".bias", out)
		}
		return l
	}
	norm := func(name string, h int, bias bool) vision.Norm {
		n := vision.Norm{Gain: get(name+".weight", h)}
		if bias {
			n.Bias = get(name+".bias", h)
		}
		return n
	}
	// The image and text stacks share the Mistral block layout.
	tower := func(name string, h, ff, heads, layers int, eps float32) vision.Tower {
		t := vision.Tower{Kind: vision.Mistral, Heads: heads, Epsilon: eps, Pairing: 1}
		for i := range layers {
			p := fmt.Sprintf("%s.layers.%d.", name, i)
			a := p + "self_attn."
			t.Layers = append(t.Layers, vision.Layer{
				N1: norm(p+"input_layernorm", h, false), N2: norm(p+"post_attention_layernorm", h, false),
				Q: linear(a+"q_proj", h, h, false), K: linear(a+"k_proj", h, h, false),
				V: linear(a+"v_proj", h, h, false), O: linear(a+"o_proj", h, h, false),
				Up: linear(p+"mlp.up_proj", h, ff, false), Gate: linear(p+"mlp.gate_proj", h, ff, false),
				Down: linear(p+"mlp.down_proj", ff, h, false),
			})
		}
		return t
	}
	m.embedding, _ = get("text_model.embed_tokens.weight", c.Vocab, c.Text).FloatTensor()
	m.text = tower("text_model", c.Text, c.TextMLP, c.TextHeads, c.TextLayers, c.TextEps)
	m.text.Causal = true
	m.textNorm = norm("text_model.norm", c.Text, false)
	m.textProject = linear("text_model.text_projection", c.Text, c.Projection, false)
	h := c.Vision
	patch := vision.Linear{Weight: get("vision_model.patch_conv.weight", h, 3, c.Patch, c.Patch), In: 3 * c.Patch * c.Patch, Out: h}
	m.visual = vision.NewPixtral(tower("vision_model", h, c.VisionMLP, c.VisionHeads, c.VisionLayers, c.VisionEps),
		c.Patch, patch, linear("vision_model.patch_merger.merging_layer", 4*h, h, false),
		norm("vision_model.ln_pre", h, false), norm("vision_model.pre_mm_projector_norm", h, false), &m.Weights)
	m.visualNorm = norm("vision_model.contrastive_pre_norm", h, false)
	m.visualProject = linear("vision_model.visual_projection", h, c.Projection, false)
	m.temporal = vision.Tower{Heads: c.TimeHeads, Epsilon: 1e-5}
	for i := range c.TimeLayers {
		p := fmt.Sprintf("temporal_encoder.blocks.%d.", i)
		m.temporal.Layers = append(m.temporal.Layers, vision.Layer{
			N1: norm(p+"norm1", h, true), N2: norm(p+"norm2", h, true),
			Q: linear(p+"q_proj", h, h, true), K: linear(p+"k_proj", h, h, true), V: linear(p+"v_proj", h, h, true),
			O: linear(p+"out_proj", h, h, true), Up: linear(p+"mlp.c_fc", h, c.TimeMLP*h, true),
			Down: linear(p+"mlp.c_proj", c.TimeMLP*h, h, true),
		})
	}
	m.temporalNorm = norm("temporal_encoder.norm", h, true)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (m *Model) LoadTokenizer(dir string) error {
	t, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"), m.cfg.Vocab)
	if err != nil {
		return err
	}
	bos, ok := t.Added["<s>"]
	eos, ok2 := t.Added["</s>"]
	if !ok || !ok2 || bos == eos || eos != m.cfg.EOS {
		return fmt.Errorf("invalid Clipstral BOS or EOS token")
	}
	t.Split = tokenizer.TekkenSplit
	m.tok = t
	return nil
}

func (m *Model) Close() {
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Model{}
}
