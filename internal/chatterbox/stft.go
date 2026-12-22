package chatterbox

import "math"

// HiFT uses a 16-point, centered STFT with a periodic Hann window and
// a four-sample hop. Store the real bins first, then the imaginary bins.
var fourier = func() [16][18]float32 {
	var basis [16][18]float32
	for i := range 16 {
		a := 2 * math.Pi * float64(i) / 16
		w := 0.5 - 0.5*math.Cos(a)
		for j := range 9 {
			s, c := math.Sincos(a * float64(j))
			basis[i][j], basis[i][j+9] = float32(w*c), float32(-w*s)
		}
	}
	return basis
}()

func sourceSpectrum(samples []float32) []float32 {
	n := len(samples)/4 + 1
	y := make([]float32, n*18)
	for i := range n {
		row := y[i*18:][:18]
		for t := range 16 {
			at := i*4 + t - 8
			if at < 0 {
				at = -at
			}
			if at >= len(samples) {
				at = 2*len(samples) - at - 2
			}
			for j, v := range fourier[t] {
				row[j] += samples[at] * v
			}
		}
	}
	return y
}

func waveform(spec []float32) []float32 {
	frames := len(spec) / 18
	n := (frames - 1) * 4
	out, weight := make([]float32, n+16), make([]float32, n+16)
	for i := range frames {
		row := spec[i*18:][:18]
		var z [18]float32
		for k := range 9 {
			m := min(math.Exp(float64(row[k])), 100) / 16
			if k != 0 && k != 8 {
				m *= 2
			}
			s, c := math.Sincos(math.Sin(float64(row[9+k])))
			z[k], z[k+9] = float32(m*c), float32(m*s)
		}
		for t := range 16 {
			var v float32
			for k, b := range fourier[t] {
				v += b * z[k]
			}
			out[4*i+t] += v
			w := fourier[t][0]
			weight[4*i+t] += w * w
		}
	}
	for i := 8; i < n+8; i++ {
		out[i] = max(-0.99, min(0.99, out[i]/weight[i]))
	}
	return out[8 : n+8]
}
