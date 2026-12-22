package sampling

import (
	"math"
	"testing"
)

func TestGreedy(t *testing.T) {
	inf := float32(math.Inf(1))
	for _, tc := range []struct {
		logits []float32
		want   int
	}{
		{nil, -1}, {[]float32{-inf, -inf}, -1}, {[]float32{0, inf}, -1},
		{[]float32{0, float32(math.NaN())}, -1}, {[]float32{-inf, -1, -1, -2}, 1},
	} {
		if got := Greedy(tc.logits); got != tc.want {
			t.Errorf("Greedy(%v) = %d, want %d", tc.logits, got, tc.want)
		}
	}
}
