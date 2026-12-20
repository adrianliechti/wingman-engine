package muse

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// Keep at least 512 spare rows for short rewinds, even if prompt batches
// are smaller. The target and assistant write an entire batch before
// reading the earliest query's window.
const (
	MaxBatch  = 512 // ordinary ring, also the Metal limit
	CUDABatch = 1024
)

type Config struct {
	NVFP4       bool      `json:"-"`
	BOS         int       `json:"bos_token_id"`
	Types       []string  `json:"layer_types"`
	Theta       []float64 `json:"layer_rope_theta"`
	Window      int       `json:"sliding_window"`
	PostEpsilon float32   `json:"post_norm_eps"`
	QueryScale  float32   `json:"qk_scale_factor"`
	Multiplier  float32   `json:"output_multiplier"`
	Cap         float32   `json:"final_logit_softcapping"`
	Activation  string    `json:"hidden_activation"`
	Bias        bool      `json:"attention_bias"`
	Rope        struct {
		Theta float64 `json:"rope_theta"`
		Kind  string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

func Parse(raw []byte) (graph.Config, *Config, error) {
	var root struct {
		Text  json.RawMessage `json:"text_config"`
		Quant struct {
			Method string `json:"quant_method"`
			Algo   string `json:"quant_algo"`
			Format string `json:"format"`
			Bits   int    `json:"bits"`
			Group  int    `json:"group_size"`
		} `json:"quantization_config"`
	}
	var c graph.Config
	var parsed *Config
	if err := json.Unmarshal(raw, &root); err != nil {
		return c, nil, err
	}
	if err := json.Unmarshal(root.Text, &c); err != nil {
		return c, nil, fmt.Errorf("muse_glimmer text_config: %w", err)
	}
	var m Config
	if err := json.Unmarshal(root.Text, &m); err != nil {
		return c, nil, err
	}
	q := root.Quant
	if c.Type == "muse_glimmer_text" && q.Method == "modelopt" && q.Algo == "MIXED_PRECISION" {
		m.NVFP4 = true
		parsed = &m
	}
	if c.Type == "muse_glimmer_text" && q.Method == checkpoint.FractionalType && q.Format == "packed" && q.Bits == 4 && q.Group == 256 {
		parsed = &m
	}
	c.Type, c.Theta = "muse_glimmer", m.Rope.Theta
	return c, parsed, nil
}

func (m *Config) Validate(c graph.Config) error {
	if len(m.Types) != c.Layers || len(m.Theta) != c.Layers || m.Window <= 0 || m.Window > 1<<30 ||
		m.PostEpsilon <= 0 || m.QueryScale <= 0 || m.Multiplier <= 0 || m.Cap <= 0 || m.BOS < 0 || m.BOS >= c.Vocab ||
		m.Activation != "silu" || m.Bias || m.Rope.Kind != "default" || c.Tied || c.Hidden%256 != 0 || c.Intermediate%256 != 0 {
		return errors.New("unsupported Muse Glimmer text configuration")
	}
	for i, kind := range m.Types {
		if (kind != "sliding_attention" && kind != "full_attention") || (m.Theta[i] != 0 && m.Theta[i] != c.Theta) {
			return fmt.Errorf("unsupported Muse attention or rotary frequency in layer %d", i)
		}
	}
	return nil
}

// Muse uses dense SwiGLU blocks, gated GQA, and separate normalization on
// both sides of each residual branch. Only the language tower is bound.
func (m *Config) Plan(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	return m.plan(c, s, limit, nil)
}

func (m *Config) plan(c graph.Config, s *checkpoint.Snapshot, limit int, draft *assistant) (*graph.Program, error) {
	h, f, d, heads := c.Hidden, c.Intermediate, c.Dim, c.Heads
	q, kv := heads*d, c.KVHeads*d
	p := &graph.Program{Config: c}
	ring := min(limit, m.Window+max(MaxBatch, c.PromptBatch))
	var err error
	alloc := p.Alloc
	matrix := func(name string, rows, cols int) *graph.Buffer {
		b := alloc(rows * cols)
		b.Name = name
		if err == nil {
			if m.NVFP4 {
				b.Packed, err = s.NVFP4(name, rows, cols)
			} else {
				b.Packed, err = s.Fractional(name, rows, cols)
			}
		}
		return b
	}
	op := p.Op
	project := func(dst, x *graph.Buffer, name string, rows, cols int) {
		op("project", dst, x, nil, matrix(name, rows, cols), rows, cols, 0, 0)
	}
	norm := func(dst, x *graph.Buffer, name string, mode int, eps float32) {
		b := alloc(h)
		b.Name, b.Vector = name+".weight", true
		b.Tensor = s.Tensors[b.Name]
		if err == nil && (!b.Tensor.Float() || !slices.Equal(b.Tensor.Shape, []int{h})) {
			err = fmt.Errorf("%s: expected a floating point vector of length %d", b.Name, h)
		}
		op("rms", dst, x, b, nil, 1, h, 0, mode).Epsilon = eps
	}
	x, normed, branch := alloc(h), alloc(h), alloc(h)
	query, key, rot, gate, mixed := alloc(q), alloc(kv), alloc(q), alloc(q), alloc(q)
	score := alloc(heads * limit)
	ff, up := alloc(f), alloc(f)
	residual := func(name string) {
		norm(branch, branch, name, graph.RMSCentered, m.PostEpsilon)
		op("add", x, x, branch, nil, 1, h, 0, 0)
	}
	const base = "model.language_model."
	embedding := matrix(base+"embed_tokens", c.Vocab, h)
	head := matrix("lm_head", c.Vocab, h)
	var features *graph.Buffer
	if draft != nil {
		features = alloc(len(draft.DFlash.Targets) * h)
	}
	op("embed4", x, nil, nil, embedding, 1, h, 0, 0)
	op("rms", x, x, nil, nil, 1, h, 0, graph.RMSUnweighted)
	for i, kind := range m.Types {
		prefix := fmt.Sprintf("%slayers.%d.", base, i)
		a := prefix + "self_attn."
		window, slots := 0, 0
		capacity := limit
		if kind == "sliding_attention" {
			// Leave room for a parallel prompt chunk and a short rewind.
			// Full-attention layers retain the entire conversation.
			window = m.Window
			capacity = ring
			if capacity < limit {
				slots = capacity
			}
			p.Window, p.Slots = window, capacity
			p.WindowBytesPerToken += int64(kv * 8)
		}
		keys, values := alloc(kv*capacity), alloc(kv*capacity)
		// Metal can grow linear history on demand. Sliding attention
		// addresses a fixed ring that must be resident from the start.
		if window == 0 {
			keys.KVRows, values.KVRows = limit, limit
		}
		p.KVBytesPerToken += int64(kv * 8)
		norm(normed, x, prefix+"input_layernorm", graph.RMSCentered, c.Epsilon)
		project(query, normed, a+"q_proj", q, h)
		project(key, normed, a+"k_proj", kv, h)
		op("project", values, normed, nil, matrix(a+"v_proj", kv, h), kv, h, kv, 0).Slots = slots
		project(gate, normed, a+"gate_proj", q, h)
		// Layout 5 normalizes and rotates the whole head. Layout 6 only normalizes.
		layout := 5
		if m.Theta[i] == 0 {
			layout = 6
		}
		op("rope4", rot, query, nil, nil, heads, d, 0, layout).QueryScale = m.QueryScale
		op("rope4", keys, key, nil, nil, c.KVHeads, d, kv, layout).Slots = slots
		scoreOp := op("score", score, rot, keys, nil, heads, d, kv, heads/c.KVHeads)
		scoreOp.Window, scoreOp.Slots = window, slots
		op("softmax", score, score, nil, nil, heads, d, 0, 0).Window = window
		mixOp := op("mix", mixed, score, values, nil, q, d, kv, heads/c.KVHeads)
		mixOp.Window, mixOp.Slots = window, slots
		op("gate4", mixed, mixed, gate, nil, heads, d, 0, 1)
		project(branch, mixed, a+"o_proj", h, q)
		residual(prefix + "post_attention_layernorm")
		norm(normed, x, prefix+"pre_feedforward_layernorm", graph.RMSCentered, c.Epsilon)
		project(ff, normed, prefix+"mlp.gate_proj", f, h)
		project(up, normed, prefix+"mlp.up_proj", f, h)
		op("gate", ff, ff, up, nil, 1, f, 0, 0)
		project(branch, ff, prefix+"mlp.down_proj", h, f)
		residual(prefix + "post_feedforward_layernorm")
		if draft != nil {
			if slot := slices.Index(draft.DFlash.Targets, i); slot >= 0 {
				op("tap", features, x, nil, nil, 1, h, 0, slot*h)
			}
		}
	}
	if draft != nil && err == nil {
		err = draft.attach(p, limit, ring, features, embedding, head)
	}
	p.Output = len(p.Steps)
	norm(normed, x, base+"norm", graph.RMSPlain, c.Epsilon)
	op("project", alloc(c.Vocab), normed, nil, head, c.Vocab, h, 0, 0)
	return p, err
}

func (m *Config) Softcap(logits []float32)    { model.Softcap(logits, m.Multiplier, m.Cap) }
func (m *Config) Greedy(logits []float32) int { return model.GreedyCapped(logits, m.Multiplier, m.Cap) }
