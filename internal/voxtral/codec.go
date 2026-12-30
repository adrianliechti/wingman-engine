package voxtral

import (
	"fmt"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
	"github.com/adrianliechti/wingman-engine/internal/kernels/residual"
)

type codecConfig struct {
	mistralConfig
	Channels   int            `json:"channels"`
	Rate       int            `json:"sampling_rate"`
	Patch      int            `json:"pretransform_patch_size"`
	Kernel     int            `json:"patch_proj_kernel_size"`
	Semantic   int            `json:"semantic_codebook_size"`
	Embedding  int            `json:"semantic_dim"`
	Levels     int            `json:"acoustic_codebook_size"`
	Codes      int            `json:"acoustic_dim"`
	WeightNorm bool           `json:"conv_weight_norm"`
	Causal     bool           `json:"causal"`
	Window     int            `json:"attn_sliding_window_size"`
	Halve      bool           `json:"half_attn_window_upon_downsampling"`
	QKEps      float32        `json:"qk_norm_eps"`
	QKNorm     bool           `json:"qk_norm"`
	Scale      bool           `json:"layer_scale"`
	Lengths    string         `json:"decoder_transformer_lengths_str"`
	Kernels    string         `json:"decoder_convs_kernels_str"`
	Strides    string         `json:"decoder_convs_strides_str"`
	Voices     map[string]int `json:"voice"`
}

func (c codecConfig) valid() bool {
	return c.Channels == 1 && c.Rate == SampleRate && c.Patch == 240 && c.Kernel == 7 && c.Semantic > 0 && c.Semantic <= 8192 &&
		c.Embedding > 0 && c.Embedding <= 256 && c.Levels == acousticLevels && c.Codes == acousticCodes &&
		c.WeightNorm && c.Causal && c.Window == 16 && c.Halve && c.QKNorm && c.QKEps > 0 && c.Scale && c.Epsilon > 0 &&
		c.Dim > 0 && c.Dim <= 1024 && c.MLP > 0 && c.MLP <= 4096 && !c.Bias && c.Heads > 0 && c.Heads <= 32 &&
		c.Heads&(c.Heads-1) == 0 && c.Heads == c.KVHeads && c.HeadDim > 0 && c.HeadDim <= 128 && c.HeadDim*c.Heads == c.Dim &&
		c.Lengths == "2,2,2,2" && c.Kernels == "3,4,4,4" && c.Strides == "1,2,2,2"
}

type codec struct {
	cfg              codecConfig
	usage, embedding checkpoint.Visual
	conv             [5]codecConv
	blocks           [4][2]codecLayer
}

type codecLayer struct {
	attn, ff, query, key         audio.LayerNorm
	attnScale, ffScale           checkpoint.Visual
	q, k, v, out, gate, up, down audio.Projection
}

type codecConv struct {
	gain, weights         checkpoint.Visual
	in, out, size, stride int
	matrix                []float32
}

func bindCodec(b *audio.Binder, c codecConfig) codec {
	const prefix = "audio_tokenizer."
	const quant = prefix + "quantizer.semantic_codebook."
	h := c.Dim
	v := codec{cfg: c, usage: b.Get(quant+"cluster_usage", c.Semantic), embedding: b.Get(quant+"embedding_sum", c.Semantic, c.Embedding)}
	conv := func(name string, in, out, size, stride int) codecConv {
		p := prefix + name + ".conv.parametrizations.weight.original"
		return codecConv{gain: b.Get(p+"0", out, 1, 1), weights: b.Get(p+"1", out, in, size), in: in, out: out, size: size, stride: stride}
	}
	v.conv[0] = conv("decoder_blocks.0", c.Embedding+c.Codes, h, 3, 1)
	for i := 1; i < 4; i++ {
		v.conv[i] = conv(fmt.Sprintf("decoder_blocks.%d", 2*i), h, h, 4, 2)
	}
	v.conv[4] = conv("output_proj", h, c.Patch, 7, 1)
	for i := range v.blocks {
		for j := range v.blocks[i] {
			p := fmt.Sprintf("%sdecoder_blocks.%d.layers.%d.", prefix, i*2+1, j)
			a, f := p+"attention.", p+"feed_forward."
			v.blocks[i][j] = codecLayer{
				attn: b.RMS(p+"attention_norm", h), ff: b.RMS(p+"ffn_norm", h),
				query: b.RMS(a+"q_norm", h), key: b.RMS(a+"k_norm", h),
				attnScale: b.Get(p+"attention_scale", h), ffScale: b.Get(p+"ffn_scale", h),
				q: b.Matrix(a+"wq", h, h), k: b.Matrix(a+"wk", h, h), v: b.Matrix(a+"wv", h, h), out: b.Matrix(a+"wo", h, h),
				gate: b.Matrix(f+"w1", h, c.MLP), up: b.Matrix(f+"w3", h, c.MLP), down: b.Matrix(f+"w2", c.MLP, h),
			}
		}
	}
	return v
}

func (c *codecConv) prepare(r *audio.Run) {
	if c.matrix != nil || !r.OK() {
		return
	}
	g, w := r.Read(c.gain), r.Read(c.weights)
	if r.OK() {
		c.matrix = convolution.CausalWeights(w, g, c.in, c.out, c.size, c.stride)
	}
}

func (c *codecConv) apply(r *audio.Run, x []float32, history *[]float32, reflect bool) []float32 {
	c.prepare(r)
	if !r.OK() {
		return nil
	}
	n, taps := len(x)/c.in, c.size/c.stride
	keep := (taps - 1) * c.in
	if *history == nil {
		*history = make([]float32, keep)
		if c.stride == 1 {
			// Replicate the first latent row at the input. The final
			// projection instead reflects its first six waveform patches.
			for i := range taps - 1 {
				j := 0
				if reflect {
					j = taps - 1 - i
				}
				copy((*history)[i*c.in:][:c.in], x[j*c.in:])
			}
		}
	}
	input := append(*history, x...)
	copy(*history, input[len(input)-keep:])
	width := taps * c.in
	windows := make([]float32, n*width)
	for i := range n {
		copy(windows[i*width:][:width], input[i*c.in:])
	}
	out := make([]float32, n*c.out*c.stride)
	r.Temporal(out, windows, c.matrix, c.weights, width, c.out*c.stride)
	return out
}

type codecHistory struct {
	conv   [5][]float32
	blocks [4][2]codecAttention
}

type codecAttention struct{ key, value []float32 }

// ALiBi slopes for Voxtral begin at 1. Each upsampling stage doubles
// the number of visible preceding rows, from two to sixteen.
func (a *codecAttention) attend(q, k, v []float32, c codecConfig, window int) {
	h, d := c.Dim, c.HeadDim
	past := len(a.key) / h
	k, v = append(a.key, k...), append(a.value, v...)
	scale := float32(1 / math.Sqrt(float64(d)))
	dense.Parallel(len(q)/d, d*(window+1), func(i int) {
		head, pos := i%c.Heads, past+i/c.Heads
		slope := float32(math.Exp2(-8 * float64(head) / float64(c.Heads)))
		row := q[i*d:][:d]
		start := max(pos-window, 0)
		var tmp [17]float32
		scores := tmp[:pos-start+1]
		for j := range scores {
			offset := (start+j)*h + head*d
			scores[j] = dense.Dot(row, k[offset:])*scale + float32(start+j-pos)*slope
		}
		attention.Softmax(scores, scores, len(scores))
		clear(row)
		for j, p := range scores {
			offset := (start+j)*h + head*d
			for z, v := range v[offset:][:d] {
				row[z] += p * v
			}
		}
	})
	keep := min(len(k), window*h)
	a.key = append(a.key[:0], k[len(k)-keep:]...)
	a.value = append(a.value[:0], v[len(v)-keep:]...)
}

func (l codecLayer) apply(r *audio.Run, x []float32, c codecConfig, history *codecAttention, window int) {
	z := r.Norm(x, l.attn, c.Epsilon)
	q := r.Norm(r.Linear(z, l.q), l.query, c.QKEps)
	k := r.Norm(r.Linear(z, l.k), l.key, c.QKEps)
	v := r.Linear(z, l.v)
	if !r.OK() {
		return
	}
	history.attend(q, k, v, c, window)
	y, scale := r.Linear(q, l.out), r.Read(l.attnScale)
	if !r.OK() {
		return
	}
	residual.GatedAdd(x, y, scale)
	z = r.Norm(x, l.ff, c.Epsilon)
	y, scale = r.SwiGLU(z, l.gate, l.up, l.down), r.Read(l.ffScale)
	if r.OK() {
		residual.GatedAdd(x, y, scale)
	}
}

// Each code row expands through three upsampling stages to eight
// contiguous patches of 240 samples at 24 kHz.
func (v *codec) decode(r *audio.Run, codes []frame, history *codecHistory) []float32 {
	usage, embedding := r.Read(v.usage), r.Read(v.embedding)
	if !r.OK() {
		return nil
	}
	c := v.cfg
	width := c.Embedding + acousticCodes
	x := make([]float32, width*len(codes))
	for i, code := range codes {
		row := x[i*width:][:width]
		id := code[0] - specialCodes
		for j, z := range embedding[id*c.Embedding:][:c.Embedding] {
			row[j] = z / max(usage[id], 1e-5)
		}
		for j, z := range code[1:] {
			row[c.Embedding+j] = float32(z-specialCodes)*2/(acousticLevels-1) - 1
		}
	}
	for i, stage := range v.blocks {
		x = v.conv[i].apply(r, x, &history.conv[i], false)
		if !r.OK() {
			return nil
		}
		for j, l := range stage {
			l.apply(r, x, c, &history.blocks[i][j], 2<<i)
			if !r.OK() {
				return nil
			}
		}
	}
	return v.conv[4].apply(r, x, &history.conv[4], true)
}
