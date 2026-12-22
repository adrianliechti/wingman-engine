package chatterbox

import (
	"math"
	"slices"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
)

type vocoder struct {
	pitch              [5]filter
	classifier, source linear
	pre, post          filter
	stages             [3]stage
}

type stage struct {
	up     filter
	down   linear
	source residualBlock
	blocks [3]residualBlock
}

// A transposed convolution normalizes over output channels and taps,
// a regular convolution over input channels and taps.
type filter struct {
	gain, direction, bias param
	in, out, size, stride int
	weights               []float32
	taps                  int
}

type residualBlock [6]struct {
	alpha    param
	conv     filter
	dilation int
}

func (b *binder) filter(name string, in, out, size, stride int) filter {
	rows, cols := out, in
	if stride > 1 {
		rows, cols = in, out
	}
	return filter{
		gain:      b.Get(name+".parametrizations.weight.original0", rows, 1, 1),
		direction: b.Get(name+".parametrizations.weight.original1", rows, cols, size),
		bias:      b.Get(name+".bias", out), in: in, out: out, size: size, stride: stride,
	}
}

func (b *binder) residual(name string, h, size int) residualBlock {
	var block residualBlock
	for i := range block {
		n := strconv.Itoa(i%2+1) + "." + strconv.Itoa(i/2)
		block[i].alpha = b.Get(name+".activations"+n+".alpha", h)
		block[i].conv = b.filter(name+".convs"+n, h, h, size, 1)
		block[i].dilation = 1
		if i%2 == 0 {
			block[i].dilation = i + 1
		}
	}
	return block
}

func (b *binder) vocoder() *vocoder {
	const name = "mel2wav."
	v := &vocoder{
		classifier: b.Linear(name+"f0_predictor.classifier", 512, 1),
		source:     b.Linear(name+"m_source.l_linear", 9, 1),
		pre:        b.filter(name+"conv_pre", 80, 512, 7, 1),
		post:       b.filter(name+"conv_post", 64, 18, 7, 1),
	}
	in := 80
	for i := range v.pitch {
		v.pitch[i] = b.filter(name+"f0_predictor.condnet."+strconv.Itoa(2*i), in, 512, 3, 1)
		in = 512
	}
	for i, stride := range []int{8, 5, 3} {
		s := &v.stages[i]
		out := in / 2
		k := strconv.Itoa(i)
		s.up = b.filter(name+"ups."+k, in, out, []int{16, 11, 7}[i], stride)
		s.down = b.Conv(name+"source_downs."+k, 18, out, []int{30, 6, 1}[i])
		s.source = b.residual(name+"source_resblocks."+k, out, []int{7, 7, 11}[i])
		for j, size := range []int{3, 7, 11} {
			s.blocks[j] = b.residual(name+"resblocks."+strconv.Itoa(3*i+j), out, size)
		}
		in = out
	}
	return v
}

func (r *run) filter(x []float32, f *filter, dilation int, alpha []float32) []float32 {
	if !r.OK() {
		return nil
	}
	if f.weights == nil {
		w, g := r.Read(f.direction), r.Read(f.gain)
		if !r.OK() {
			return nil
		}
		f.weights, f.taps = convolution.Normalize1D(w, g, f.in, f.out, f.size, f.stride)
	}
	n, out := len(x)/f.in, f.stride*f.out
	y := make([]float32, n*out)
	if g, ok := r.Device.(Accelerator); ok {
		r.Err = g.Temporal(y, x, f.weights, alpha, f.in, out, f.taps, dilation)
	} else {
		if len(alpha) > 0 {
			if cap(r.snake) < len(x) {
				r.snake = make([]float32, len(x))
			}
			activation.Snake(r.snake, x, alpha)
			x = r.snake[:len(x)]
		}
		const chunk = 512
		size := min(n, chunk) * f.in * f.taps
		if cap(r.windows) < size {
			r.windows = make([]float32, size)
		}
		for start := 0; start < n; start += chunk {
			if !r.OK() {
				return nil
			}
			end := min(n, start+chunk)
			convolution.Dilated1D(y[start*out:end*out], r.windows[:size], x, f.weights, f.in, out, f.taps, dilation, start)
		}
	}
	audio.AddBias(y, r.Read(f.bias))
	return y
}

func (r *run) residual(x []float32, block *residualBlock) []float32 {
	y := slices.Clone(x)
	for i := 0; i < len(block); i += 2 {
		a, b := &block[i], &block[i+1]
		z := r.filter(y, &a.conv, a.dilation, r.Read(a.alpha))
		z = r.filter(z, &b.conv, b.dilation, r.Read(b.alpha))
		audio.Add(y, z)
	}
	return y
}

func (r *run) pitch(mel []float32) []float32 {
	x := mel
	for i := range r.voc.pitch {
		x = r.filter(x, &r.voc.pitch[i], 1, nil)
		for j, v := range x {
			if v < 0 {
				x[j] = float32(math.Expm1(float64(v)))
			}
		}
	}
	f0 := r.Linear(x, r.voc.classifier)
	for i, x := range f0 {
		f0[i] = max(x, -x)
	}
	return f0
}

// Excite nine harmonics with random phase and add noise. Unvoiced
// frames receive only the noise component. Each 50 Hz frame spans 480 samples.
func (r *run) source(f0 []float32) []float32 {
	w, b := r.Read(r.voc.source.W), r.Read(r.voc.source.B)
	if !r.OK() {
		return nil
	}
	var phase [9]float64
	for i := 1; i < len(phase); i++ {
		phase[i] = (2*r.rng.Float64() - 1) * math.Pi
	}
	out := make([]float32, len(f0)*480)
	var angle float64
	for i := range out {
		f := f0[i/480]
		angle += 2 * math.Pi * float64(f) / SampleRate
		sum := b[0]
		for k, g := range w {
			noise := r.rng.NormFloat64()
			v := noise / 30
			if f > 10 {
				v = 0.1*math.Sin(angle*float64(k+1)+phase[k]) + 0.003*noise
			}
			sum += float32(v) * g
		}
		out[i] = float32(math.Tanh(float64(sum)))
	}
	return out
}

func (r *run) decode(mel, source []float32) []float32 {
	spectrum := sourceSpectrum(source)
	x := r.filter(mel, &r.voc.pre, 1, nil)
	for i := range r.voc.stages {
		l := &r.voc.stages[i]
		x = r.filter(leaky(x, 0.1), &l.up, 1, nil)
		if !r.OK() {
			return nil
		}
		h := l.up.out
		if i == 2 {
			x = slices.Concat(x[h:2*h], x)
		}
		stride := []int{15, 3, 1}[i]
		s := r.Conv(spectrum, l.down, l.down.In/18, stride/2, stride, len(x)/h)
		audio.Add(x, r.residual(s, &l.source))
		y := r.residual(x, &l.blocks[0])
		for j := 1; j < len(l.blocks); j++ {
			audio.Add(y, r.residual(x, &l.blocks[j]))
		}
		for j := range y {
			y[j] /= 3
		}
		x = y
	}
	return r.filter(leaky(x, 0.01), &r.voc.post, 1, nil)
}

func (r *run) vocode(mel []float32) []float32 {
	source := r.source(r.pitch(mel))
	if !r.OK() {
		return nil
	}
	spec := r.decode(mel, source)
	if !r.OK() {
		return nil
	}
	wav := waveform(spec)
	// Suppress the first 20 ms and fade in over the next 20 ms.
	clear(wav[:480])
	for i := range 480 {
		wav[480+i] *= float32(0.5 - 0.5*math.Cos(math.Pi*float64(i)/479))
	}
	return wav
}
