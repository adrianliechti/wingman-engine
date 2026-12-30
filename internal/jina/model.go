// Package jina runs the Jina retrieval, ranking and decision checkpoints.
// These are forward-only models. Each request selects rows from the final
// hidden states instead of decoding a completion.
package jina

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const (
	Omni     = "JinaEmbeddingsV5OmniModel"
	Ranking  = "JinaForRanking"
	Decision = "JinaDecisionV1ForDecision"
)

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", model.ErrInvalidRequest, fmt.Sprintf(format, args...))
}

type textConfig struct {
	Dim        int      `json:"head_dim"`
	KVHeads    int      `json:"num_key_value_heads"`
	Vocab      int      `json:"vocab_size"`
	Hidden     int      `json:"hidden_size"`
	MLP        int      `json:"intermediate_size"`
	Heads      int      `json:"num_attention_heads"`
	Layers     int      `json:"num_hidden_layers"`
	MaxLen     int      `json:"max_position_embeddings"`
	Window     int      `json:"sliding_window"`
	Types      []string `json:"layer_types"`
	Epsilon    float32  `json:"rms_norm_eps"`
	Activation string   `json:"hidden_act"`
	Bias       bool     `json:"attention_bias"`
	Theta      float64  `json:"rope_theta"`
	Rope       struct {
		Theta float64 `json:"rope_theta"`
		Kind  string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

type config struct {
	Type          string          `json:"model_type"`
	Architectures []string        `json:"architectures"`
	Text          textConfig      `json:"text_config"`
	Vision        json.RawMessage `json:"vision_config"`
	Audio         audioConfig     `json:"audio_config"`
	Tasks         []string        `json:"task_names"`
	Special       []int           `json:"special_token_ids"`
	ImageToken    int             `json:"image_token_id"`
	VideoToken    int             `json:"video_token_id"`
	VisionStart   int             `json:"vision_start_token_id"`
	VisionEnd     int             `json:"vision_end_token_id"`
	AudioToken    int             `json:"audio_token_id"`
	AudioStart    int             `json:"audio_start_token_id"`
	AudioEnd      int             `json:"audio_end_token_id"`
}

type param = checkpoint.Visual

type block struct {
	window, dim, kvHeads              int
	theta                             float64
	inputNorm, postNorm, qNorm, kNorm param
	q, k, v, o, gate, up, down        param
}

type Model struct {
	Architecture                   string
	Limit, Hidden, Shards, Tensors int
	SourceBytes                    int64
	Tasks                          []string
	Device                         graph.EncoderDevice

	cfg       config
	tok       *tokenizer.BPE
	embedding checkpoint.Tensor
	layers    []block
	norm      param
	projector [2]param
	tasks     map[string]*task
	audio     *audioEncoder
	Weights   checkpoint.FloatCache
}

type task struct {
	vision                   *vision.Encoder
	tokens, audio, audioBias param
	adapters                 map[weightKey]Adapter
}

type Adapter = checkpoint.Adapter

type weightKey struct {
	file   string
	offset int64
}

func key(p param) weightKey {
	t, _ := p.FloatTensor()
	return weightKey{t.File, t.Offset}
}

// A binder records the first checkpoint error while checking the entire
// layout. No payloads are read until inference.
type binder struct {
	*checkpoint.Snapshot
	err error
}

func (b *binder) get(name string, shape ...int) param {
	if b.err != nil {
		return param{}
	}
	v, err := b.Visual(name, shape...)
	b.err = err
	return v
}

// Open validates the checkpoint and its task adapters. Inspect can use
// the result directly without loading tokenizer.json or opening a device.
func Open(dir string) (*Model, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c config
	if err = json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	if len(c.Architectures) != 1 {
		return nil, fmt.Errorf("expected one Jina architecture")
	}
	arch := c.Architectures[0]
	var base string
	switch arch {
	case Ranking:
		if err = json.Unmarshal(raw, &c.Text); err != nil {
			return nil, err
		}
		base = "model."
	case Omni:
		base = "language_model."
		c.Text.Theta = c.Text.Rope.Theta
	default:
		return nil, fmt.Errorf("unknown Jina architecture %q", arch)
	}
	t := c.Text
	if t.Hidden < 1 || t.Hidden > 8192 || t.Vocab < 1 || t.Vocab > 1<<20 || t.MLP < 1 || t.MLP > 32768 ||
		t.Layers < 1 || t.Layers > 128 || t.Heads < 1 || t.Heads > 128 || t.MaxLen < 1 || t.MaxLen > 1<<20 ||
		t.Activation != "silu" || t.Bias || t.Epsilon <= 0 || t.Window > 1<<20 ||
		(arch == Ranking && len(t.Types) != t.Layers) || (arch == Omni && (len(t.Types) != 0 || t.Rope.Kind != "default")) {
		return nil, fmt.Errorf("invalid %s text configuration", arch)
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: c, Architecture: arch, Limit: t.MaxLen, Hidden: t.Hidden, Shards: s.Shards, Tensors: len(s.Tensors), SourceBytes: s.Size}
	b := binder{Snapshot: s}
	b.get(base+"embed_tokens.weight", t.Vocab, t.Hidden)
	m.embedding = s.Tensors[base+"embed_tokens.weight"]
	m.norm = b.get(base+"norm.weight", t.Hidden)
	switch arch {
	case Omni:
		if c.Type != "jina_embeddings_v5_omni" || len(c.Tasks) == 0 || len(c.Special) != 7 {
			return nil, fmt.Errorf("invalid Jina Omni configuration")
		}
		if err := m.bindOmni(dir, &b); err != nil {
			return nil, err
		}
	case Ranking:
		if c.Type != "qwen3" || t.Hidden%2 != 0 {
			return nil, fmt.Errorf("invalid Jina reranker configuration")
		}
		m.projector[0] = b.get("projector.0.weight", t.Hidden/2, t.Hidden)
		m.projector[1] = b.get("projector.2.weight", t.Hidden/2, t.Hidden/2)
	}
	for i := range t.Layers {
		l := block{dim: t.Dim, kvHeads: t.KVHeads, theta: t.Theta}
		if len(t.Types) > 0 {
			switch t.Types[i] {
			case "sliding_attention":
				if t.Window <= 0 {
					return nil, fmt.Errorf("missing sliding window at layer %d", i)
				}
				l.window = t.Window
			case "full_attention":
			default:
				return nil, fmt.Errorf("unsupported Jina layer %q", t.Types[i])
			}
		}
		if t.Dim < 2 || t.Dim > 512 || t.Dim%2 != 0 || t.KVHeads < 1 || t.Heads%t.KVHeads != 0 || l.theta <= 0 {
			return nil, fmt.Errorf("invalid Jina attention at layer %d", i)
		}
		p := fmt.Sprintf("%slayers.%d.", base, i)
		attn := p + "self_attn."
		l.inputNorm = b.get(p+"input_layernorm.weight", t.Hidden)
		l.postNorm = b.get(p+"post_attention_layernorm.weight", t.Hidden)
		l.qNorm = b.get(attn+"q_norm.weight", t.Dim)
		l.kNorm = b.get(attn+"k_norm.weight", t.Dim)
		l.q = b.get(attn+"q_proj.weight", t.Heads*t.Dim, t.Hidden)
		l.k = b.get(attn+"k_proj.weight", t.KVHeads*t.Dim, t.Hidden)
		l.v = b.get(attn+"v_proj.weight", t.KVHeads*t.Dim, t.Hidden)
		l.o = b.get(attn+"o_proj.weight", t.Hidden, t.Heads*t.Dim)
		l.gate = b.get(p+"mlp.gate_proj.weight", t.MLP, t.Hidden)
		l.up = b.get(p+"mlp.up_proj.weight", t.MLP, t.Hidden)
		l.down = b.get(p+"mlp.down_proj.weight", t.Hidden, t.MLP)
		m.layers = append(m.layers, l)
	}
	if b.err != nil {
		return nil, b.err
	}
	return m, nil
}

func (m *Model) bindOmni(dir string, b *binder) error {
	c := m.cfg
	seen := map[int]bool{}
	for _, id := range []int{c.VisionStart, c.VisionEnd, c.ImageToken, c.VideoToken, c.AudioToken, c.AudioStart, c.AudioEnd} {
		if id < 0 || id >= c.Text.Vocab || seen[id] || !slices.Contains(c.Special, id) {
			return fmt.Errorf("invalid Omni special tokens")
		}
		seen[id] = true
	}
	m.tasks = map[string]*task{}
	if err := m.bindAudio(b); err != nil {
		return err
	}
	for _, name := range c.Tasks {
		if !slices.Contains([]string{"retrieval", "classification", "clustering", "text-matching"}, name) || m.tasks[name] != nil {
			return fmt.Errorf("invalid Omni task %q", name)
		}
		k := strings.ReplaceAll(name, "-", "_")
		v, err := vision.NewOmni(m.Hidden, c.Vision, b.Snapshot, k)
		if err != nil {
			return err
		}
		if v == nil {
			return fmt.Errorf("missing Omni vision configuration")
		}
		t := &task{vision: v, tokens: b.get("task_token_embeddings."+k, len(c.Special), m.Hidden),
			audio:     b.get("audio_projectors."+k+".weight", m.Hidden, c.Audio.Hidden),
			audioBias: b.get("audio_projectors."+k+".bias", m.Hidden)}
		if err = m.bindAdapter(filepath.Join(dir, "adapters", name), t, b.Snapshot); err != nil {
			return fmt.Errorf("%s adapter: %w", name, err)
		}
		m.tasks[name] = t
		m.Tasks = append(m.Tasks, name)
	}
	if m.tasks["retrieval"] == nil {
		return fmt.Errorf("missing retrieval adapter")
	}
	return b.err
}

func (m *Model) bindAdapter(dir string, t *task, s *checkpoint.Snapshot) error {
	var cfg struct {
		Type  string  `json:"peft_type"`
		Rank  int     `json:"r"`
		Alpha float64 `json:"lora_alpha"`
	}
	data, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
	if err != nil {
		return err
	}
	if err = json.Unmarshal(data, &cfg); err != nil {
		return err
	}
	// All four v5.1 adapters are trained with alpha/r = 1.
	if cfg.Type != "LORA" || cfg.Rank < 1 || cfg.Rank > 1024 || cfg.Alpha != float64(cfg.Rank) {
		return fmt.Errorf("unsupported LoRA configuration")
	}
	a, err := checkpoint.OpenShard(filepath.Join(dir, "adapter_model.safetensors"))
	if err != nil {
		return err
	}
	t.adapters = make(map[weightKey]Adapter)
	for name, w := range s.Tensors {
		if len(w.Shape) != 2 || !(strings.HasPrefix(name, "visual.blocks.") || strings.HasPrefix(name, "audio_tower.layers.") || strings.HasPrefix(name, "language_model.layers.")) {
			continue
		}
		prefix := "base_model.model." + strings.TrimSuffix(name, ".weight")
		x, err := a.Visual(prefix+".lora_A.weight", cfg.Rank, w.Shape[1])
		if err != nil {
			return err
		}
		y, err := a.Visual(prefix+".lora_B.weight", w.Shape[0], cfg.Rank)
		if err != nil {
			return err
		}
		t.adapters[weightKey{w.File, w.Offset}] = Adapter{A: x, B: y, Rank: cfg.Rank}
	}
	if len(t.adapters)*2 != len(a.Tensors) {
		return fmt.Errorf("unmatched LoRA weights")
	}
	m.Shards += a.Shards
	m.Tensors += len(a.Tensors)
	m.SourceBytes += a.Size
	return nil
}

func (m *Model) LoadTokenizer(dir string) error {
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"), m.cfg.Text.Vocab)
	if err == nil {
		tok.Split = tokenizer.Qwen2Split
		m.tok = tok
	}
	if err != nil {
		return err
	}
	return m.checkTokens()
}

// Close releases the encoder device and its host-side caches.
func (m *Model) Close() {
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Model{}
}
