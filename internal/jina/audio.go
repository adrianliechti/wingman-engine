package jina

import (
	"fmt"
	"math"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

type audioConfig struct {
	Hidden int `json:"d_model"`
	Heads  int `json:"encoder_attention_heads"`
	MLP    int `json:"encoder_ffn_dim"`
	Layers int `json:"encoder_layers"`
	Window int `json:"n_window"`
	Mel    int `json:"num_mel_bins"`
}

type affine struct{ w, b param }

type audioBlock struct {
	norm, final  affine
	q, k, v, out affine
	fc1, fc2     affine
}

type audioEncoder struct {
	first, second, post affine
	blocks              []audioBlock
}

func (m *Model) bindAudio(b *binder) error {
	c := m.cfg.Audio
	h := c.Hidden
	if h < 4 || h > 4096 || h%2 != 0 || c.Heads < 1 || h%c.Heads != 0 || h/c.Heads > 128 ||
		c.MLP < 1 || c.MLP > 16384 || c.Layers < 1 || c.Layers > 128 || c.Window < 1 || c.Window > 1500 || c.Mel != melBins {
		return fmt.Errorf("invalid Jina Omni audio configuration")
	}
	get := func(name string, shape ...int) affine {
		return affine{b.get("audio_tower."+name+".weight", shape...), b.get("audio_tower."+name+".bias", shape[0])}
	}
	a := &audioEncoder{first: get("conv1", h, c.Mel, 3), second: get("conv2", h, h, 3), post: get("ln_post", h)}
	for i := range c.Layers {
		p := fmt.Sprintf("layers.%d.", i)
		att := p + "self_attn."
		a.blocks = append(a.blocks, audioBlock{
			norm: get(p+"self_attn_layer_norm", h), final: get(p+"final_layer_norm", h),
			q: get(att+"q_proj", h, h), k: affine{w: b.get("audio_tower."+att+"k_proj.weight", h, h)},
			v: get(att+"v_proj", h, h), out: get(att+"out_proj", h, h),
			fc1: get(p+"fc1", c.MLP, h), fc2: get(p+"fc2", h, c.MLP),
		})
	}
	m.audio = a
	return b.err
}

const (
	sampleRate = 16000
	maxSamples = sampleRate * 30
	hop        = 160
	fftSize    = 400
	spectrum   = fftSize/2 + 1
	melBins    = 128
)

// The Whisper feature extractor uses a periodic Hann window and a Slaney
// mel bank. Fold the window into the two DFT matrices and share the tables
// across all audio inputs.
var audioTables = sync.OnceValues(func() ([]float32, []float32) {
	dft := make([]float32, spectrum*2*fftSize)
	for i := range spectrum {
		for j := range fftSize {
			a := 2 * math.Pi * float64(j) / fftSize
			w := 0.5 * (1 - math.Cos(a))
			s, c := math.Sincos(a * float64(i))
			dft[i*fftSize+j], dft[(i+spectrum)*fftSize+j] = float32(w*c), float32(w*s)
		}
	}
	var points [melBins + 2]float64
	step := math.Log(6.4) / 27
	for i := range points {
		mel := float64(i) * (15 + math.Log(8)/step) / (melBins + 1)
		points[i] = mel * 200 / 3
		if mel > 15 {
			points[i] = 1000 * math.Exp((mel-15)*step)
		}
	}
	bank := make([]float32, melBins*spectrum)
	for i := range melBins {
		a, b, c := points[i], points[i+1], points[i+2]
		for j := range spectrum {
			f := float64(j*sampleRate) / fftSize
			bank[i*spectrum+j] = float32(2 * max(0, min((f-a)/(b-a), (c-f)/(c-b))) / (c - a))
		}
	}
	return dft, bank
})

func audioFrames(samples int) int { return (samples + hop - 1) / hop }

func logMel(samples []float32) []float32 {
	peak := float32(1)
	for _, v := range samples {
		peak = max(peak, v, -v)
	}
	// Reflect the ends of the zero-padded 30s input. Only two windows
	// past the last valid frame can contribute to the global log floor.
	n := audioFrames(len(samples))
	frames := min(n+2, maxSamples/hop)
	x := make([]float32, frames*fftSize)
	for i := range frames {
		for j := range fftSize {
			k := i*hop + j - fftSize/2
			if k < 0 {
				k = -k
			}
			if k >= maxSamples {
				k = 2*maxSamples - k - 2
			}
			if k < len(samples) {
				x[i*fftSize+j] = samples[k] / peak
			}
		}
	}
	dft, bank := audioTables()
	freq := make([]float32, frames*2*spectrum)
	dense.Multiply(freq, x, dft, frames, 2*spectrum, fftSize)
	for i := range frames {
		for j := range spectrum {
			re, im := freq[2*i*spectrum+j], freq[(2*i+1)*spectrum+j]
			freq[i*spectrum+j] = re*re + im*im
		}
	}
	features := make([]float32, frames*melBins)
	dense.Multiply(features, freq, bank, frames, melBins, spectrum)
	maximum := float32(-10)
	for i, v := range features {
		features[i] = float32(math.Log10(max(1e-10, float64(v))))
		maximum = max(maximum, features[i])
	}
	features = features[:n*melBins]
	for i, v := range features {
		features[i] = (max(maximum-8, v) + 4) / 4
	}
	return features
}

func (r *run) affine(x []float32, p affine, in int) []float32 {
	y := r.linear(x, p.w, in)
	bias(y, r.read(p.b))
	return y
}

func (r *run) layerNorm(dst, x []float32, p affine) {
	w, b := r.read(p.w), r.read(p.b)
	if r.err == nil {
		dense.Normalize(dst, x, w, b, len(w), 1e-5)
	}
}

// Convolutions operate independently on 2*window feature frames. Pack the
// three neighboring samples per channel in checkpoint order.
func (r *run) convolve(x []float32, p affine, channels, stride int) []float32 {
	n := len(x) / channels
	rows := (n + stride - 1) / stride
	cols := make([]float32, rows*channels*3)
	window := 2 * r.cfg.Audio.Window
	for i := range rows {
		center := i * stride
		for j := range 3 {
			t := center - 1 + j
			if t < 0 || t >= n || t/window != center/window {
				continue
			}
			for c, v := range x[t*channels:][:channels] {
				cols[(i*channels+c)*3+j] = v
			}
		}
	}
	y := r.affine(cols, p, channels*3)
	dense.GELU(y, false)
	return y
}

func (r *run) encodeAudio(samples []float32) ([]float32, error) {
	a, c := r.audio, r.cfg.Audio
	h := c.Hidden
	x := r.convolve(logMel(samples), a.first, c.Mel, 1)
	x = r.convolve(x, a.second, h, 2)
	if r.err != nil {
		return nil, r.err
	}
	rows := len(x) / h
	for j := range h / 2 {
		freq := math.Pow(10000, -float64(j)/float64(h/2-1))
		for i := range rows {
			sn, cs := math.Sincos(float64(i%c.Window) * freq)
			x[i*h+j] += float32(sn)
			x[i*h+j+h/2] += float32(cs)
		}
	}
	buf := make([]float32, len(x))
	for _, b := range a.blocks {
		r.layerNorm(buf, x, b.norm)
		q, k, v := r.affine(buf, b.q, h), r.affine(buf, b.k, h), r.affine(buf, b.v, h)
		if r.err != nil {
			return nil, r.err
		}
		for i := 0; i < rows; i += c.Window {
			begin, end := i*h, min(rows, i+c.Window)*h
			if err := r.Attention(q[begin:end], k[begin:end], v[begin:end], nil, nil, c.Heads, c.Heads, h/c.Heads, false); err != nil {
				return nil, err
			}
		}
		add(x, r.affine(q, b.out, h))
		r.layerNorm(buf, x, b.final)
		z := r.affine(buf, b.fc1, h)
		dense.GELU(z, false)
		add(x, r.affine(z, b.fc2, c.MLP))
		if r.err != nil {
			return nil, r.err
		}
	}
	for i := range rows / 2 {
		for j := range h {
			buf[i*h+j] = (x[2*i*h+j] + x[(2*i+1)*h+j]) / 2
		}
	}
	buf = buf[:rows/2*h]
	r.layerNorm(buf, buf, a.post)
	y := r.affine(buf, affine{r.task.audio, r.task.audioBias}, h)
	return y, r.err
}
