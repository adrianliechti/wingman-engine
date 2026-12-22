package chatterbox

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const (
	hidden      = 1024
	heads       = 16
	layers      = 24
	speechVocab = 6563
	// One speaker vector, the longest prompt, text, BOS and sampled codes.
	contextSize = 1 + 375 + MaxTextTokens + 1 + MaxSpeechTokens
)

// GPT-2 Conv1D weights are stored [input, output]. Transpose once at
// binding time so both executors can use their standard dense projections.
type transposed struct{ t checkpoint.Tensor }

func (w transposed) Format() string { return "F32" }
func (w transposed) Size() int      { return int(w.t.Size) }
func (w transposed) Load() (*checkpoint.Weight, error) {
	p := &checkpoint.Weight{Rows: w.t.Shape[1], Cols: w.t.Shape[0], DType: w.Format(), Native: make([]float32, w.Size()/4)}
	return p, w.transpose(nil, p.Native)
}

func (w transposed) LoadInto(dst []byte) error {
	return w.transpose(dst, nil)
}

func (w transposed) transpose(dst []byte, native []float32) error {
	src, err := w.t.LoadCPU(0, "")
	if err != nil {
		return err
	}
	defer src.Close()
	in, out := src.Rows, src.Cols
	const tile = 32
	dense.Parallel((out+tile-1)/tile, tile*in, func(block int) {
		for i := 0; i < in; i += tile {
			for j := block * tile; j < min(out, (block+1)*tile); j++ {
				for k := i; k < min(in, i+tile); k++ {
					bits := binary.LittleEndian.Uint32(src.Data[(k*out+j)*4:])
					if native != nil {
						native[j*in+k] = math.Float32frombits(bits)
					} else {
						binary.LittleEndian.PutUint32(dst[(j*in+k)*4:], bits)
					}
				}
			}
		}
	})
	return nil
}

func plan(s *checkpoint.Snapshot) (*graph.Program, *embeddings, error) {
	p := &graph.Program{Config: graph.Config{
		Type: Architecture, Hidden: hidden, Intermediate: 4 * hidden, Heads: heads, KVHeads: heads, Dim: hidden / heads,
		Layers: layers, Epsilon: 1e-5, Vocab: speechVocab, MaxLen: contextSize, EOS: stopSpeech,
	}, KVBytesPerToken: 2 * layers * hidden * 4}
	var err error
	tensor := func(name string, shape ...int) checkpoint.Tensor {
		t := s.Tensors[name]
		if err == nil && (t.DType != "F32" || !slices.Equal(t.Shape, shape)) {
			err = fmt.Errorf("%s: expected F32 %v, got %s %v", name, shape, t.DType, t.Shape)
		}
		return t
	}
	table := &embeddings{
		text:     tensor("text_emb.weight", vocabulary, hidden),
		speech:   tensor("speech_emb.weight", speechVocab, hidden),
		position: tensor("tfmr.wpe.weight", 8196, hidden),
		speaker:  tensor("cond_enc.spkr_enc.weight", hidden, 256),
		bias:     tensor("cond_enc.spkr_enc.bias", hidden),
	}
	param := func(name string, shape ...int) *graph.Buffer {
		n := 1
		for _, d := range shape {
			n *= d
		}
		b := p.Alloc(n)
		b.Name, b.Tensor, b.Vector = name, tensor(name, shape...), len(shape) == 1
		return b
	}
	x, z := p.Alloc(hidden), p.Alloc(hidden)
	p.Lexical, p.Table = x, table
	norm := func(name string) {
		p.Op("m_norm", z, x, param(name+".weight", hidden), param(name+".bias", hidden), 1, hidden, 0, 0)
	}
	project := func(name string, dst, src *graph.Buffer) *graph.Buffer {
		w := param(name+".weight", src.N, dst.N)
		w.Packed = transposed{w.Tensor}
		p.Op("project", dst, src, nil, w, dst.N, src.N, 0, 0)
		return param(name+".bias", dst.N)
	}
	residual := func(bias *graph.Buffer) {
		p.Op("add", z, z, bias, nil, 1, hidden, 0, 0)
		p.Op("add", x, x, z, nil, 1, hidden, 0, 0)
	}
	qkv, q, ff := p.Alloc(3*hidden), p.Alloc(hidden), p.Alloc(4*hidden)
	scores := p.Alloc(heads * contextSize)
	for i := range layers {
		name := fmt.Sprintf("tfmr.h.%d.", i)
		norm(name + "ln_1")
		bias := project(name+"attn.c_attn", qkv, z)
		k, v := p.Alloc(hidden*contextSize), p.Alloc(hidden*contextSize)
		p.Op("slice_bias", q, qkv, bias, nil, 1, hidden, 0, 0)
		p.Op("slice_bias", k, qkv, bias, nil, 1, hidden, hidden, hidden)
		p.Op("slice_bias", v, qkv, bias, nil, 1, hidden, hidden, 2*hidden)
		p.Op("score", scores, q, k, nil, heads, hidden/heads, hidden, 1)
		p.Op("softmax", scores, scores, nil, nil, heads, 0, 0, 0)
		p.Op("mix", q, scores, v, nil, hidden, hidden/heads, hidden, 1)
		residual(project(name+"attn.c_proj", z, q))
		norm(name + "ln_2")
		bias = project(name+"mlp.c_fc", ff, z)
		p.Op("gelu", ff, ff, bias, nil, 1, ff.N, 0, 0).GELU = true
		residual(project(name+"mlp.c_proj", z, ff))
	}
	p.Output = len(p.Steps)
	norm("tfmr.ln_f")
	logits := p.Alloc(speechVocab)
	p.Op("project", logits, z, nil, param("speech_head.weight", speechVocab, hidden), speechVocab, hidden, 0, 0)
	p.Op("add", logits, logits, param("speech_head.bias", speechVocab), nil, 1, speechVocab, 0, 0)
	return p, table, err
}

// The mixed T3 sequence is [speaker, prompt codes, text, speech BOS,
// generated codes]. Only read the requested rows of the large text table.
type embeddings struct {
	text, speech, position, speaker, bias checkpoint.Tensor
	codes, positions, projection, offset  []float32
	prefix                                []float32
	cached                                *voice
}

func (e *embeddings) Open() error {
	for _, p := range []struct {
		tensor checkpoint.Tensor
		dst    *[]float32
		count  int
	}{
		{e.speech, &e.codes, speechVocab * hidden},
		{e.position, &e.positions, contextSize * hidden},
		{e.speaker, &e.projection, hidden * 256},
		{e.bias, &e.offset, hidden},
	} {
		w, err := p.tensor.LoadCPU(0, "")
		if err != nil {
			return err
		}
		*p.dst = make([]float32, p.count)
		for i := 0; i < p.count; i += w.Cols {
			w.Row((*p.dst)[i:i+w.Cols], i/w.Cols)
		}
		w.Close()
	}
	return nil
}
func (e *embeddings) Close()       { *e = embeddings{} }
func (e *embeddings) Bytes() int64 { return e.text.Size }

// Speech fetches rows by absolute position in the active voice and text
// prefix. There is no token history to checkpoint or rewind in the table.
func (e *embeddings) NewSession() graph.TableSession { return e }
func (e *embeddings) Resume([]int)                   {}
func (e *embeddings) Checkpoint(bool)                {}
func (e *embeddings) Rewind(int)                     {}

func (e *embeddings) prepare(v *voice, text []int) (int, error) {
	rows, err := e.text.ReadRows(text)
	if err != nil {
		return 0, err
	}
	n := 1 + len(v.prompt)
	e.prefix = make([]float32, (n+len(text))*hidden)
	copy(e.prefix[n*hidden:], rows)
	if e.cached == v {
		return n, nil
	}
	e.cached = nil
	dense.Multiply(e.prefix, v.speaker, e.projection, 1, hidden, 256)
	for i, x := range e.offset {
		e.prefix[i] += x
	}
	for i, id := range v.prompt {
		copy(e.prefix[(i+1)*hidden:][:hidden], e.codes[id*hidden:])
	}
	return 0, nil
}

func (e *embeddings) Fetch(dst []float32, ids []int, pos int) error {
	for i, id := range ids {
		at := (pos + i) * hidden
		src := e.codes[id*hidden:]
		if at < len(e.prefix) {
			src = e.prefix[at:]
		}
		for j, v := range e.positions[at:][:hidden] {
			dst[i*hidden+j] = src[j] + v
		}
	}
	return nil
}

func (r *run) predict(v *voice, text []int, req Request) ([]int, error) {
	pos, err := r.table.prepare(v, text)
	if err != nil {
		return nil, err
	}
	defer func() { r.table.prefix = nil }()
	input := make([]int, len(r.table.prefix)/hidden+1-pos)
	input[len(input)-1] = startSpeech
	out := make([]int, 0, req.MaxTokens)
	seen := make([]bool, speechVocab)
	seen[startSpeech] = true
	ids := make([]int, speechVocab)
	for range req.MaxTokens {
		logits, err := r.Decoder.Forward(r.Ctx, input, pos)
		if err != nil {
			return nil, err
		}
		// Only the built-in voice is shared between requests.
		if v == r.builtin {
			r.table.cached = v
		}
		pos += len(input)
		id := r.sample(logits, seen, ids, req)
		if id < 0 {
			return nil, fmt.Errorf("invalid speech token probabilities")
		}
		if id == stopSpeech {
			break
		}
		if id < speechCodes {
			out = append(out, id)
		}
		seen[startSpeech] = false
		seen[id] = true
		input = []int{id}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%w: Chatterbox produced no speech, try a shorter phrase or split the text at sentence boundaries", model.ErrInvalidRequest)
	}
	return out, nil
}

// Turbo applies its repetition penalty after temperature, top-k and top-p.
// Penalize each distinct code once, regardless of the number of occurrences.
func (r *run) sample(x []float32, seen []bool, ids []int, req Request) int {
	for i, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return -1
		}
		ids[i] = i
	}
	temp := req.Temperature
	if temp > 0 {
		slices.SortFunc(ids, func(i, j int) int {
			if x[i] > x[j] {
				return -1
			}
			if x[i] < x[j] {
				return 1
			}
			return i - j
		})
		ids = ids[:min(req.TopK, len(ids))]
		if req.TopP < 1 {
			var sum float64
			peak := x[ids[0]]
			for _, i := range ids {
				sum += math.Exp(float64(x[i]-peak) / temp)
			}
			var acc float64
			for j, i := range ids {
				acc += math.Exp(float64(x[i]-peak) / temp)
				if acc >= req.TopP*sum {
					ids = ids[:j+1]
					break
				}
			}
		}
	}
	best := ids[0]
	for _, i := range ids {
		if seen[i] {
			if x[i] < 0 {
				x[i] *= float32(req.RepetitionPenalty)
			} else {
				x[i] /= float32(req.RepetitionPenalty)
			}
		}
		if x[i] > x[best] {
			best = i
		}
	}
	if temp == 0 {
		return best
	}
	var total float64
	for _, i := range ids {
		total += math.Exp(float64(x[i]-x[best]) / temp)
	}
	target := r.rng.Float64() * total
	for _, i := range ids {
		target -= math.Exp(float64(x[i]-x[best]) / temp)
		if target <= 0 {
			return i
		}
	}
	return best
}
