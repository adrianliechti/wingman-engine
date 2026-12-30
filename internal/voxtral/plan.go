// Package voxtral runs Mistral's real-time transcription and speech models.
package voxtral

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

const (
	Realtime = "voxtral_realtime"
	TTS      = "voxtral_tts"
	encoder  = "voxtral_realtime_encoder"
	acoustic = "voxtral_acoustic"
)

func readConfig(dir, file string, val any) error {
	data, err := os.ReadFile(filepath.Join(dir, file))
	if err != nil {
		return err
	}
	if err = json.Unmarshal(data, val); err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	return nil
}

func validTransformer(c graph.Config) bool {
	return c.Hidden >= 32 && c.Hidden <= 4096 && c.Hidden%2 == 0 && c.Intermediate > 0 && c.Intermediate <= 16384 &&
		c.Heads > 0 && c.Heads <= 64 && c.KVHeads > 0 && c.Heads%c.KVHeads == 0 && c.Dim >= 32 && c.Dim <= 128 && c.Dim%2 == 0 &&
		c.Layers >= 1 && c.Layers <= 64 && c.Epsilon > 0 && c.Theta > 0
}

// Each audio request is serialized by its Engine. Only the current chunk
// of activations is held here. The executor may fetch sub-batches.
type rows struct {
	data       []float32
	pos, width int
}

func (*rows) Open() error                      { return nil }
func (r *rows) Close()                         { r.data = nil }
func (*rows) Bytes() int64                     { return 0 }
func (r *rows) NewSession() graph.TableSession { return r }
func (*rows) Resume([]int)                     {}
func (*rows) Checkpoint(bool)                  {}
func (*rows) Rewind(int)                       {}
func (r *rows) Fetch(dst []float32, ids []int, pos int) error {
	i, n := (pos-r.pos)*r.width, len(ids)*r.width
	if i < 0 || i+n > len(r.data) || len(dst) != n {
		return fmt.Errorf("invalid Voxtral embedding range")
	}
	copy(dst, r.data[i:i+n])
	return nil
}

type transformer struct {
	plan  *graph.Program
	run   graph.Executor
	input *rows
	delay []adaptiveNorm
}

func (t *transformer) forward(ctx context.Context, x []float32, pos int) ([]float32, error) {
	t.input.data, t.input.pos = x, pos
	defer func() { t.input.data = nil }()
	return t.run.Forward(ctx, make([]int, len(x)/t.input.width), pos)
}

func (t *transformer) close() {
	if t.run != nil {
		t.run.Close()
	}
}

// Both decoders and the streaming audio tower use pre-norm SwiGLU blocks.
// Transformers exports Q/K with split halves. The original TTS snapshot
// uses adjacent pairs. Only the audio tower has projection biases.
func plan(b *audio.Binder, c graph.Config, window int) transformer {
	audioTower, flow := c.Type == encoder, c.Type == acoustic
	original := c.Type == TTS || flow
	h, f, d := c.Hidden, c.Intermediate, c.Dim
	q, kv := c.Heads*d, c.KVHeads*d
	table := &rows{width: h}
	p := &graph.Program{Config: c, Table: table, AllRows: c.Type != TTS, DensePrompt: true, KVBytesPerToken: int64(8 * kv * c.Layers)}
	t := transformer{plan: p, input: table}
	capacity, slots := c.MaxLen, 0
	if flow {
		p.KVBytesPerToken = 0
	}
	if window > 0 {
		capacity = window + c.PromptBatch
		slots = capacity
		p.Window, p.Slots, p.WindowBytesPerToken = window, capacity, p.KVBytesPerToken
	}
	param := func(name string, shape ...int) *graph.Buffer {
		v := b.Get(name, shape...)
		buf := p.Alloc(v.Count)
		buf.Name, buf.Vector = name, len(shape) == 1
		buf.Tensor, _ = v.FloatTensor()
		return buf
	}
	x, z, res := p.Alloc(h), p.Alloc(h), p.Alloc(h)
	p.Lexical = x
	query, key, value, mixed := p.Alloc(q), p.Alloc(kv), p.Alloc(kv), p.Alloc(q)
	var rot, scores *graph.Buffer
	if !flow {
		rot, scores = p.Alloc(q), p.Alloc(c.Heads*capacity)
	}
	gate, up := p.Alloc(f), p.Alloc(f)
	project := func(dst, src *graph.Buffer, name string, bias bool) {
		w := param(name+".weight", dst.N, src.N)
		p.Op("project", dst, src, nil, w, dst.N, src.N, 0, 0)
		if bias {
			p.Op("add", dst, dst, param(name+".bias", dst.N), nil, 1, dst.N, 0, 0)
		}
	}
	norm := func(dst *graph.Buffer, name string) *graph.Buffer {
		g := param(name+".weight", h)
		p.Op("rms", dst, x, g, nil, 1, h, 0, graph.RMSPlain)
		return g
	}
	base, layout := "language_model.model.", graph.RopeSplit
	if audioTower {
		base = "audio_tower."
	}
	if original {
		base, layout = "", graph.RopeAdjacent
	}
	if flow {
		base = "acoustic_transformer."
	}
	for i := range c.Layers {
		prefix := fmt.Sprintf("%slayers.%d.", base, i)
		ln1, ln2 := "input_layernorm", "post_attention_layernorm"
		attn, mlp := prefix+"self_attn.", prefix+"mlp."
		wq, wk, wv, wo := "q_proj", "k_proj", "v_proj", "o_proj"
		w1, w2, w3 := "gate_proj", "down_proj", "up_proj"
		if audioTower {
			ln1, ln2 = "self_attn_layer_norm", "final_layer_norm"
		}
		if original {
			ln1, ln2 = "attention_norm", "ffn_norm"
			attn, mlp = prefix+"attention.", prefix+"feed_forward."
			wq, wk, wv, wo = "wq", "wk", "wv", "wo"
			w1, w2, w3 = "w1", "w2", "w3"
		}
		norm(z, prefix+ln1)
		project(query, z, attn+wq, audioTower)
		project(key, z, attn+wk, false)
		project(value, z, attn+wv, audioTower)
		if flow {
			p.Op("triplet", mixed, query, key, value, c.Heads, d, kv, c.Heads/c.KVHeads).QueryScale = float32(1 / math.Sqrt(float64(d)))
		} else {
			keys, values := p.Alloc(kv*capacity), p.Alloc(kv*capacity)
			if window == 0 {
				keys.KVRows, values.KVRows = capacity, capacity
			}
			p.Op("rope4", rot, query, nil, nil, c.Heads, d, 0, layout)
			p.Op("rope4", keys, key, nil, nil, c.KVHeads, d, kv, layout).Slots = slots
			p.Op("rope4", values, value, nil, nil, c.KVHeads, d, kv, graph.StoreValue).Slots = slots
			score := p.Op("score", scores, rot, keys, nil, c.Heads, d, kv, c.Heads/c.KVHeads)
			score.Window, score.Slots = window, slots
			p.Op("softmax", scores, scores, nil, nil, c.Heads, d, 0, 0).Window = window
			mix := p.Op("mix", mixed, scores, values, nil, q, d, kv, c.Heads/c.KVHeads)
			mix.Window, mix.Slots = window, slots
		}
		project(res, mixed, attn+wo, audioTower)
		p.Op("add", x, x, res, nil, 1, h, 0, 0)
		gain := norm(z, prefix+ln2)
		if c.Type == Realtime {
			gain.Mutable = true
			t.delay = append(t.delay, adaptiveNorm{
				gain: gain, base: b.Get(gain.Name, h),
				first:  b.Get(prefix+"ada_rms_norm.linear1.weight", 32, h),
				second: b.Get(prefix+"ada_rms_norm.linear2.weight", h, 32),
			})
		}
		project(gate, z, mlp+w1, false)
		project(up, z, mlp+w3, false)
		p.Op("gate", gate, gate, up, nil, 1, f, 0, 0)
		project(res, gate, mlp+w2, audioTower)
		p.Op("add", x, x, res, nil, 1, h, 0, 0)
	}
	p.Output = len(p.Steps)
	// Only the speech decoder consumes the final row alone. Realtime
	// checks every prediction in a batch of anticipated pauses.
	out := p.Alloc(h)
	norm(out, base+"norm")
	if c.Type == Realtime {
		project(p.Alloc(c.Vocab), out, base+"embed_tokens", false)
	}
	if p.AllRows {
		p.Output = len(p.Steps)
	}
	return t
}

// Bind creates an executor for each transformer on the selected backend.
type Bind func(*graph.Program) (graph.Executor, error)

type adaptiveNorm struct {
	gain                *graph.Buffer
	base, first, second checkpoint.Visual
}
