// Package normalization implements row and head normalization.
package normalization

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Rows normalizes a batch of rows, each with width h.
func Rows(dst, x, gain, bias []float32, h int, eps float32) {
	dense.Parallel(len(x)/h, h, func(i int) {
		Row(dst[i*h:][:h], x[i*h:][:h], gain, bias, eps)
	})
}

// Row applies RMSNorm or, with a bias vector, LayerNorm. An empty
// gain selects the unweighted RMS used by Gemma's value projections.
func Row(dst, x, gain, bias []float32, eps float32) {
	if len(bias) == 0 {
		RMS{Epsilon: eps}.Row(dst, x, gain)
		return
	}
	var mean, ss float32
	for _, v := range x {
		mean += v
	}
	mean /= float32(len(x))
	for _, v := range x {
		ss += (v - mean) * (v - mean)
	}
	scale := float32(1 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for j, v := range x {
		v = (v - mean) * scale
		if len(gain) > 0 {
			v *= gain[j]
		}
		dst[j] = v + bias[j]
	}
}
