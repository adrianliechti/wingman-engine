// Package recurrent advances the per-channel state of recurrent layers.
package recurrent

import "math"

// Decay evaluates exp(-exp(rate) * softplus(x+bias)) for each head.
func Decay(dst, x, rate, bias []float32) {
	for i := range dst {
		z := float64(x[i] + bias[i])
		dst[i] = float32(math.Exp(-math.Exp(float64(rate[i])) * (max(0, z) + math.Log1p(math.Exp(-math.Abs(z))))))
	}
}
