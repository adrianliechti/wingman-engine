package attention

import (
	"math"
	"slices"
)

// Softmax normalizes the score rows in x. The two slices may alias.
func Softmax(dst, x []float32, width int) {
	for len(x) > 0 {
		peak := slices.Max(x[:width])
		var sum float32
		for i, v := range x[:width] {
			f := float32(math.Exp(float64(v - peak)))
			dst[i] = f
			sum += f
		}
		for i := range width {
			dst[i] /= sum
		}
		x, dst = x[width:], dst[width:]
	}
}
