package embedding

import (
	"math"
	"testing"
)

func TestPLE(t *testing.T) {
	// The scaled inner products are -4, 0 and 4. The signed square root
	// gives opposite gates for the two outer streams and a half in between.
	query := []float32{1, 1, 1}
	key := []float32{-4, 0, 4}
	out := make([]float32, 3)
	PLE(out, query, key, []float32{2})
	for i, x := range []float64{-2, 0, 2} {
		want := 2 / (1 + math.Exp(-x))
		if diff := math.Abs(float64(out[i]) - want); !(diff < 1e-6) {
			t.Errorf("stream %d = %g, want %g", i, out[i], want)
		}
	}
}
