package chatterbox

import (
	"math"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
)

// The acoustic tokenizer is a six-layer transformer with a parallel
// depthwise convolution on the values (FSMN) and ternary quantization.
type speechTokenizer struct {
	first, second, quantize linear
	layers                  [6]tokenizerLayer
}

type tokenizerLayer struct {
	attn, ff             norm
	q, k, v, o, up, down linear
	memory               param
}

func (b *binder) tokenizer() *speechTokenizer {
	const p = "tokenizer.encoder."
	t := &speechTokenizer{
		first:    b.Conv(p+"conv1", 128, 1280, 3),
		second:   b.Conv(p+"conv2", 1280, 1280, 3),
		quantize: b.Linear("tokenizer.quantizer._codebook.project_down", 1280, 8),
	}
	for i := range t.layers {
		name := p + "blocks." + strconv.Itoa(i) + "."
		t.layers[i] = tokenizerLayer{
			attn:   b.Norm(name+"attn_ln", 1280),
			q:      b.Linear(name+"attn.query", 1280, 1280),
			k:      b.Matrix(name+"attn.key", 1280, 1280),
			v:      b.Linear(name+"attn.value", 1280, 1280),
			o:      b.Linear(name+"attn.out", 1280, 1280),
			memory: b.Get(name+"attn.fsmn_block.weight", 1280, 1, 31),
			ff:     b.Norm(name+"mlp_ln", 1280),
			up:     b.Linear(name+"mlp.0", 1280, 5120),
			down:   b.Linear(name+"mlp.2", 5120, 1280),
		}
	}
	return t
}

func (r *run) tokenize(samples []float32) []int {
	if !r.OK() {
		return nil
	}
	t := r.tokenizer
	n := len(samples) / 160
	x := audio.LogMel(samples, len(samples), n)
	n = (n + 1) / 2
	x = r.Conv(x, t.first, 3, 1, 2, n)
	activation.GELU(x, false)
	n = (n + 1) / 2
	x = r.Conv(x, t.second, 3, 1, 2, n)
	activation.GELU(x, false)
	for i := range t.layers {
		l := &t.layers[i]
		y := r.Norm(x, l.attn, 1e-5)
		q, k, v := r.Linear(y, l.q), r.Linear(y, l.k), r.Linear(y, l.v)
		memory := r.Read(l.memory)
		if !r.OK() {
			return nil
		}
		attention.RoPEBatch(q, k, 20, 20, 64, 0, 10000)
		r.Attend(q, k, v, 20, 64)
		y = r.Linear(q, l.o)
		if !r.OK() {
			return nil
		}
		convolution.AddDepthwise(y, v, memory, 1280, 31)
		audio.Add(y, v)
		audio.Add(x, y)
		audio.Add(x, r.GELU(r.Norm(x, l.ff, 1e-5), l.up, l.down))
	}
	values := r.Linear(x, t.quantize)
	if !r.OK() {
		return nil
	}
	ids := make([]int, n)
	for i := range ids {
		code := 0
		for j := 7; j >= 0; j-- {
			code = 3*code + 1 + int(math.RoundToEven(0.9990000128746033*math.Tanh(float64(values[i*8+j]))))
		}
		ids[i] = code
	}
	return ids
}
