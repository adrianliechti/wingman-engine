package jina

import (
	"fmt"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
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
		c.MLP < 1 || c.MLP > 16384 || c.Layers < 1 || c.Layers > 128 || c.Window < 1 || c.Window > 1500 || c.Mel != audio.MelBins {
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

func (r *run) affine(x []float32, p affine, in int) []float32 {
	y := r.linear(x, p.w, in)
	bias(y, r.read(p.b))
	return y
}

func (r *run) layerNorm(dst, x []float32, p affine) {
	w, b := r.read(p.w), r.read(p.b)
	if r.err == nil {
		normalization.Rows(dst, x, w, b, len(w), 1e-5)
	}
}

// Convolutions operate independently on 2*window feature frames. Pack the
// three neighboring samples per channel in checkpoint order.
func (r *run) convolve(x []float32, p affine, channels, stride int) []float32 {
	cols := convolution.Patches1D(x, channels, stride, 2*r.cfg.Audio.Window)
	y := r.affine(cols, p, channels*3)
	activation.GELU(y, false)
	return y
}

func (r *run) encodeAudio(samples []float32) ([]float32, error) {
	a, c := r.audio, r.cfg.Audio
	h := c.Hidden
	x := r.convolve(audio.LogMel(samples, audio.WindowSamples, audio.Frames(len(samples))), a.first, c.Mel, 1)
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
		activation.GELU(z, false)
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
