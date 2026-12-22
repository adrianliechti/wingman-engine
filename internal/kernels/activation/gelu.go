// Package activation implements nonlinear activations and gates.
package activation

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// TanhGELU evaluates the tanh approximation for one gate.
func TanhGELU(x float32) float32 {
	v := float64(x)
	return float32(0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v))))
}

// GELU transforms a batch in place with either the tanh approximation or erf.
func GELU(x []float32, approx bool) {
	dense.Parallel((len(x)+1023)/1024, 1024, func(i int) {
		for j := i * 1024; j < min((i+1)*1024, len(x)); j++ {
			if approx {
				x[j] = TanhGELU(x[j])
			} else {
				v := float64(x[j])
				x[j] = float32(0.5 * v * (1 + math.Erf(v/math.Sqrt2)))
			}
		}
	})
}
