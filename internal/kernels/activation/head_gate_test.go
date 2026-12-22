package activation

import (
	"math"
	"testing"
)

func TestHeadGate(t *testing.T) {
	plain := []float32{0, 1, -1, 0}
	interleaved := []float32{1, 2, 0, 1, 3, 4, -1, 0}
	for _, packed := range []bool{false, true} {
		gates := plain
		if packed {
			gates = interleaved
		}
		x := []float32{2, 3, 4, 5}
		HeadGate(x, x, gates, 2, packed)
		for i, gate := range plain {
			want := float64(i+2) / (1 + math.Exp(-float64(gate)))
			if diff := math.Abs(float64(x[i]) - want); !(diff < 2e-7) {
				t.Errorf("interleaved %t channel %d gave %g, want %g", packed, i, x[i], want)
			}
		}
	}
}
