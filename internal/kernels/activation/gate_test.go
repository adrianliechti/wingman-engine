package activation

import (
	"math"
	"slices"
	"testing"
)

func TestGateInPlace(t *testing.T) {
	gate := []float32{-4, -0.25, 0, 0.125, 1, 3}
	up := []float32{1, -2, 3, 4, -5, 0.5}
	got := slices.Clone(gate)
	Gate(got, got, up, 3)
	for i, x := range gate {
		want := float64(x) * float64(up[i]) / (1 + math.Exp(-float64(x)))
		if diff := math.Abs(float64(got[i]) - want); !(diff < 3e-7) {
			t.Fatalf("gate[%d] = %g, want %g", i, got[i], want)
		}
	}
}
