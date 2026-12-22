package chatterbox

import (
	"math"
	"strconv"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

type voiceEncoder struct {
	lstm [3]lstmLayer
	proj linear
}

type lstmLayer struct {
	input, hidden, biasI, biasH param
}

func (b *binder) voiceEncoder() voiceEncoder {
	v := voiceEncoder{proj: b.Linear("proj", 256, 256)}
	width := 40
	for i := range v.lstm {
		k := strconv.Itoa(i)
		v.lstm[i] = lstmLayer{
			input:  b.Get("lstm.weight_ih_l"+k, 1024, width),
			hidden: b.Get("lstm.weight_hh_l"+k, 1024, 256),
			biasI:  b.Get("lstm.bias_ih_l"+k, 1024),
			biasH:  b.Get("lstm.bias_hh_l"+k, 1024),
		}
		width = 256
	}
	return v
}

var voiceBank = sync.OnceValue(func() []float32 { return audio.Slaney(16000, 400, 40) })

// Trim frames more than 20 dB below the loudest 2048-sample frame.
func trim(x []float32) []float32 {
	energy := make([]float64, 1+len(x)/512)
	var peak float64
	for i := range energy {
		for _, v := range x[max(0, i*512-1024):min(len(x), i*512+1024)] {
			energy[i] += float64(v) * float64(v)
		}
		peak = max(peak, energy[i])
	}
	if peak == 0 {
		return x
	}
	first, last := 0, len(energy)-1
	for energy[first] <= peak*0.01 {
		first++
	}
	for energy[last] <= peak*0.01 {
		last--
	}
	return x[first*512 : min(len(x), (last+1)*512)]
}

// At 1.3 windows/s the speaker encoder advances 77 mel frames. Keep a
// partial final window if it covers at least 80% of the 160 frames.
func voiceWindows(x []float32) ([]float32, int) {
	x = trim(x)
	n := 1 + len(x)/160
	freq := audio.ReflectedPower(x, audio.WhisperDFT(), len(x), n, 400, 160, 200)
	mel := make([]float32, n*40)
	dense.Multiply(mel, freq, voiceBank(), n, 40, 201)
	count := 1 + max(0, n-128)/77
	windows := make([]float32, count*160*40)
	for i := range count {
		copy(windows[i*160*40:][:160*40], mel[i*77*40:])
	}
	return windows, count
}

func unit(x []float32) {
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	scale := float32(1 / math.Sqrt(max(1e-24, sum)))
	for i := range x {
		x[i] *= scale
	}
}

func (r *run) speaker(x []float32) []float32 {
	if !r.OK() {
		return nil
	}
	features, count := voiceWindows(x)
	for i, l := range r.veModel.lstm {
		features = r.lstm(features, count, l, i == 2)
		if !r.OK() {
			return nil
		}
	}
	y := r.Linear(features, r.veModel.proj)
	if !r.OK() {
		return nil
	}
	out := make([]float32, 256)
	for i := range count {
		row := y[i*256:][:256]
		for j, v := range row {
			row[j] = max(0, v)
		}
		unit(row)
		audio.Add(out, row)
	}
	unit(out)
	return out
}

// Project all input frames together, then batch the recurrent projection
// across independent windows at each frame. Gate order is i, f, g, o.
func (r *run) lstm(x []float32, count int, l lstmLayer, last bool) []float32 {
	wi, wh := r.Read(l.input), r.Read(l.hidden)
	bi, bh := r.Read(l.biasI), r.Read(l.biasH)
	if !r.OK() {
		return nil
	}
	gates := make([]float32, count*160*1024)
	dense.Multiply(gates, x, wi, count*160, 1024, len(wi)/1024)
	add := make([]float32, count*1024)
	h, c := make([]float32, count*256), make([]float32, count*256)
	var seq []float32
	if !last {
		seq = make([]float32, count*160*256)
	}
	for t := range 160 {
		if !r.OK() {
			return nil
		}
		dense.Multiply(add, h, wh, count, 1024, 256)
		for i := range count {
			g := gates[(i*160+t)*1024:][:1024]
			for j := range g {
				g[j] += bi[j] + add[i*1024+j] + bh[j]
			}
			for j := range 256 {
				k := i*256 + j
				c[k] = activation.Sigmoid(g[j+256])*c[k] + activation.Sigmoid(g[j])*float32(math.Tanh(float64(g[j+512])))
				h[k] = activation.Sigmoid(g[j+768]) * float32(math.Tanh(float64(c[k])))
			}
			if !last {
				copy(seq[(i*160+t)*256:][:256], h[i*256:])
			}
		}
	}
	if last {
		return h
	}
	return seq
}
