package chatterbox

import (
	"math"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/dense"
)

func (r *run) reference(samples []float32) *voice {
	x := normalizeLoudness(samples)
	prompt := audio.Resample(x, SampleRate, audio.SampleRate)
	clip := x[:min(len(x), 10*SampleRate)]
	short := audio.Prompt16k(clip)
	v := &voice{}
	v.prompt = r.tokenize(prompt)
	v.codes = r.tokenize(short)
	if !r.OK() {
		return nil
	}
	// The decoder conditions on exactly two mel frames per speech code.
	n := min(len(v.codes), len(clip)/960)
	v.codes = v.codes[:n]
	v.features = promptFeatures(clip, n*2)
	v.speaker = r.speaker(prompt)
	v.embedding = r.xvector(short)
	return v
}

// Normalize the prompt to -27 LUFS using the two K-weighting biquads at
// 24 kHz and the absolute and relative gates of BS.1770.
func normalizeLoudness(x []float32) []float32 {
	energy := make([]float64, len(x)+1)
	var s1, s2, h1, h2 float64
	for i, v := range x {
		s := 1.4882072262438641*float64(v) + s1
		s1 = -2.2484806333108724*float64(v) + 1.3917702523418953*s + s2
		s2 = 0.9061921336117813*float64(v) - 0.5376889788866684*s
		h := 0.9901252808218954*s + h1
		h1 = -1.9802505616437909*s + 1.9802015643872017*h + h2
		h2 = 0.9901252808218954*s - 0.9802995589003801*h
		energy[i+1] = energy[i] + h*h
	}
	const step = SampleRate / 10
	n := int(math.RoundToEven(float64(len(x))/step)) - 3
	gated := func(floor float64) float64 {
		var sum, count float64
		for i := range n {
			power := (energy[min(len(x), (i+4)*step)] - energy[i*step]) / (4 * step)
			if power > floor {
				sum += power
				count++
			}
		}
		return sum / max(1, count)
	}
	floor := math.Pow(10, (-70+0.691)/10)
	power := gated(max(floor, gated(floor)/10))
	if power == 0 {
		return x
	}
	gain := float32(math.Sqrt(math.Pow(10, (-27+0.691)/10) / power))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * gain
	}
	return out
}

var promptTables = sync.OnceValues(func() ([]float32, []float32) {
	return audio.HannDFT(1920), audio.Slaney(SampleRate, 1920, 80)
})

func promptFeatures(x []float32, n int) []float32 {
	dft, bank := promptTables()
	spec := audio.ReflectedPower(x, dft, len(x), n, 1920, 480, 720)
	for i, v := range spec {
		spec[i] = float32(math.Sqrt(float64(v) + 1e-9))
	}
	y := make([]float32, n*80)
	dense.Multiply(y, spec, bank, n, 80, 961)
	for i, v := range y {
		y[i] = float32(math.Log(max(1e-5, float64(v))))
	}
	return y
}
