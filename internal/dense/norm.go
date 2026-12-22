package dense

import "math"

// Normalize applies RMSNorm or, with a bias vector, LayerNorm. An empty
// gain selects the unweighted RMS used by Gemma's value projections.
func Normalize(dst, x, gain, b []float32, h int, eps float32) {
	Parallel(len(x)/h, h, func(i int) {
		row := x[i*h:][:h]
		var mean, ss float32
		if len(b) > 0 {
			for _, v := range row {
				mean += v
			}
			mean /= float32(h)
		}
		for _, v := range row {
			ss += (v - mean) * (v - mean)
		}
		scale := float32(1 / math.Sqrt(float64(ss/float32(h)+eps)))
		y := dst[i*h:][:h]
		for j, v := range row {
			v = (v - mean) * scale
			if len(gain) > 0 {
				v *= gain[j]
			}
			if len(b) > 0 {
				v += b[j]
			}
			y[j] = v
		}
	})
}
