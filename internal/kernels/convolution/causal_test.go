package convolution

import (
	"math"
	"testing"
)

func TestCausal(t *testing.T) {
	taps := []float32{.5, .4, -.25, 1, -.25, .5, 1, .125}
	for _, d := range []int{1, 3} {
		history := make([]float32, 3*d*2)
		var rows [24][2]float32
		var dst [2]float32
		for pos := range rows {
			rows[pos] = [2]float32{float32(pos%5) - 2, float32(pos%7) - 3}
			Causal(dst[:], history, rows[pos][:], taps, pos, d)
			for channel, got := range dst {
				var v float64
				for k := 0; k < 4 && k*d <= pos; k++ {
					v += float64(rows[pos-k*d][channel]) * float64(taps[channel*4+3-k])
				}
				want := v / (1 + math.Exp(-v))
				if diff := math.Abs(float64(got) - want); !(diff < 1e-6) {
					t.Fatalf("dilation %d row %d channel %d = %g, want %g", d, pos, channel, got, want)
				}
			}
		}
	}
}
