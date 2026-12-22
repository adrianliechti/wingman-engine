package activation

import (
	"math"
	"testing"
)

func TestGELU(t *testing.T) {
	for _, approx := range []bool{false, true} {
		x := make([]float32, 1025)
		for i := range x {
			x[i] = float32(i-512) / 128
		}
		GELU(x, approx)
		for i, v := range x {
			z := float64(i-512) / 128
			want := z * math.Erfc(-z/math.Sqrt2) / 2
			tol := 2e-7
			if approx {
				tol = 5e-4
			}
			if diff := math.Abs(float64(v) - want); !(diff < tol) {
				t.Fatalf("GELU(%g) = %g, want %g", z, v, want)
			}
		}
	}
}
