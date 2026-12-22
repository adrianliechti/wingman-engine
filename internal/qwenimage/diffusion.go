package qwenimage

import (
	"context"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
	"github.com/adrianliechti/wingman-engine/internal/kernels/residual"
)

type scheduler struct {
	Class    string  `json:"_class_name"`
	Steps    int     `json:"num_train_timesteps"`
	Shift    float64 `json:"shift"`
	Dynamic  bool    `json:"use_dynamic_shifting"`
	Kind     string  `json:"time_shift_type"`
	BaseSize int     `json:"base_image_seq_len"`
	MaxSize  int     `json:"max_image_seq_len"`
	Base     float64 `json:"base_shift"`
	Max      float64 `json:"max_shift"`
	Terminal float64 `json:"shift_terminal"`
}

// Turbo is distilled for the exact schedule in model_index.json. The original
// uses resolution-dependent exponential shifting and a terminal stretch.
func (m *Model) schedule(tokens, steps int) ([]float32, error) {
	s := m.scheduler
	if s.Class != "FlowMatchEulerDiscreteScheduler" || s.Steps != 1000 || s.Shift != 1 {
		return nil, fmt.Errorf("unsupported Qwen-Image scheduler")
	}
	if m.sigmas != nil {
		if len(m.sigmas) != 8 || m.sigmas[0] != 1 || s.Dynamic || s.Terminal != 0 {
			return nil, fmt.Errorf("invalid Qwen-Image Turbo schedule")
		}
		if steps != 0 && steps != len(m.sigmas) {
			return nil, fmt.Errorf("Qwen-Image Turbo requires the saved %d-step schedule", len(m.sigmas))
		}
		out := make([]float32, len(m.sigmas)+1)
		for i, v := range m.sigmas {
			if v <= 0 || (i > 0 && v >= m.sigmas[i-1]) {
				return nil, fmt.Errorf("invalid Qwen-Image Turbo sigma at step %d", i+1)
			}
			out[i] = float32(v)
		}
		return out, nil
	}
	if !s.Dynamic || s.Kind != "exponential" || s.MaxSize <= s.BaseSize || s.Terminal <= 0 || s.Terminal >= 1 {
		return nil, fmt.Errorf("invalid Qwen-Image dynamic schedule or missing sample_sigmas")
	}
	if steps == 0 {
		steps = 40
	}
	if steps < 2 || steps > 1000 {
		return nil, fmt.Errorf("Qwen-Image steps must be between 2 and 1000")
	}
	mu := s.Base + (s.Max-s.Base)*float64(tokens-s.BaseSize)/float64(s.MaxSize-s.BaseSize)
	shift := math.Exp(mu)
	sigma := func(i int) float64 { return shift / (shift + float64(i)/float64(steps-i)) }
	stretch := (1 - s.Terminal) / (1 - sigma(steps-1))
	out := make([]float32, steps+1)
	for i := range steps {
		out[i] = float32(1 - (1-sigma(i))*stretch)
	}
	return out, nil
}

func (w *workspace) positions(prefix, width, height int) []rotation {
	d := w.dit.Dim
	n := width * height
	if n == 0 {
		n = prefix
	}
	rot := make([]rotation, n*d/2)
	for i := range n {
		pos := [3]int{i, i, i}
		if width > 0 {
			pos = [3]int{prefix, i/width - height/2, i%width - width/2}
		}
		off := i * d / 2
		for j, dim := range w.dit.Axes {
			angles(rot[off:], dim, pos[j], 10000)
			off += dim / 2
		}
	}
	return rot
}

func (w *workspace) timestep(sigma float32) (mod, output []float32) {
	x := make([]float32, 256)
	for i := range 128 {
		s, c := math.Sincos(float64(sigma*1000) * math.Pow(10000, -float64(i)/128))
		x[i], x[i+128] = float32(c), float32(s)
	}
	x = w.project(w.timeIn, x)
	for i, v := range x {
		x[i] = silu(v)
	}
	x = w.project(w.timeOut, x)
	for i, v := range x {
		x[i] = silu(v)
	}
	mod = w.project(w.modulation, x)
	h := w.dit.Heads * w.dit.Dim
	for i, v := range mod {
		if i/h%2 == 0 {
			mod[i] = 1 + v
		} else {
			mod[i] = float32(math.Tanh(float64(v)))
		}
	}
	if sigma != 0 {
		output = w.project(w.normOut, x)
		for i := range output {
			output[i]++
		}
	}
	return mod, output
}

// Prefix states are causal and use a constant timestep of zero. Save their
// rotated keys and values once per layer, before the image denoising loop.
func (w *workspace) transform(x []float32, rot []rotation, cache []kv, sigma float32) []float32 {
	prefix := sigma == 0
	h := w.dit.Heads * w.dit.Dim
	mod, out := w.timestep(sigma)
	if w.err != nil {
		return nil
	}
	if !prefix && w.Device != nil {
		layers := make([]Layer, len(w.diffusion))
		for i, b := range w.diffusion {
			layers[i] = Layer{
				Q: b.q.weight, K: b.k.weight, V: b.v.weight, O: b.o.weight,
				Gate: b.gate.weight, Up: b.up.weight, Down: b.down.weight,
				QNorm: b.qNorm, KNorm: b.kNorm, PrefixK: cache[i].k, PrefixV: cache[i].v,
			}
		}
		angles := make([]float32, len(rot)*2)
		for i, r := range rot {
			angles[2*i], angles[2*i+1] = r.cos, r.sin
		}
		var done bool
		done, w.err = w.Device.Denoise(x, mod, angles, layers, w.dit.Epsilon)
		if w.err != nil {
			return nil
		}
		if done {
			normalization.Image(x, x, out, w.dit.Epsilon, true)
			return w.project(w.imageOut, x)
		}
	}
	buf := make([]float32, len(x))
	for i, b := range w.diffusion {
		normalization.Image(buf, x, mod[:h], w.dit.Epsilon, true)
		y, keys := w.attention(b, buf, rot, cache[i], prefix, true)
		if prefix {
			cache[i] = keys
		}
		residual.GatedAdd(x, y, mod[h:2*h])
		normalization.Image(buf, x, mod[2*h:3*h], w.dit.Epsilon, true)
		residual.GatedAdd(x, w.mlp(b, buf), mod[3*h:])
		if w.err != nil {
			return nil
		}
	}
	if prefix {
		return nil
	}
	normalization.Image(buf, x, out, w.dit.Epsilon, true)
	return w.project(w.imageOut, buf)
}

func (w *workspace) condition(x []float32) []kv {
	gain := w.read(w.textNorm)
	for i := range gain {
		gain[i]++
	}
	normalization.Image(x, x, gain, w.dit.Epsilon, false)
	x = w.project(w.textIn, x)
	for i, v := range x {
		z := float64(v)
		x[i] = float32(0.5 * z * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(z+0.044715*z*z*z))))
	}
	x = w.project(w.textOut, x)
	if w.err != nil {
		return nil
	}
	cache := make([]kv, len(w.diffusion))
	w.transform(x, w.positions(len(x)/w.textOut.out, 0, 0), cache, 0)
	return cache
}

func (m *Model) Generate(ctx context.Context, prompt string, width, height, steps int, seed uint64, progress func(int, int)) (*image.NRGBA, error) {
	if strings.TrimSpace(prompt) == "" {
		return nil, fmt.Errorf("image prompt is required")
	}
	if width < 32 || height < 32 || width > 4096 || height > 4096 || width%32 != 0 || height%32 != 0 || width*height > 5<<20 {
		return nil, fmt.Errorf("image dimensions must be multiples of 32, up to 4096 per side and 5 megapixels")
	}
	width, height = width/scale, height/scale
	sigmas, err := m.schedule(width*height, steps)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ids, drop, err := m.tokens(prompt)
	if err != nil {
		return nil, err
	}
	w := workspace{Model: m, ctx: ctx, raw: make([]byte, m.maxBytes), weight: make([]float32, m.maxElements)}
	text := w.encode(ids, drop)
	if w.err != nil {
		return nil, w.err
	}
	if m.Device != nil {
		m.Device.CacheWeights(true)
	}
	cache := w.condition(text)
	if w.err != nil {
		return nil, w.err
	}
	rot := w.positions(len(ids)-drop, width, height)
	z := make([]float32, width*height*m.dit.In)
	rng := rand.New(rand.NewPCG(seed, 0))
	for i := range z {
		z[i] = float32(rng.NormFloat64())
	}
	for i, sigma := range sigmas[:len(sigmas)-1] {
		x := w.project(w.imageIn, z)
		velocity := w.transform(x, rot, cache, sigma)
		if w.err != nil {
			return nil, w.err
		}
		dt := sigmas[i+1] - sigma
		for j, v := range velocity {
			z[j] += dt * v
		}
		if progress != nil {
			progress(i+1, len(sigmas)-1)
		}
	}
	if m.Device != nil {
		m.Device.CacheWeights(false)
	}
	for i, v := range z {
		c := i % m.vae.Channels
		z[i] = v*m.vae.Std[c] + m.vae.Mean[c]
	}
	return w.decode(z, width, height)
}
