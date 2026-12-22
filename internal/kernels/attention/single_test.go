package attention

import (
	"context"
	"math"
	"slices"
	"testing"
)

func TestAttention(t *testing.T) {
	// More than one tile, with a masked tail or a cached prefix.
	const rows, d = 67, 4
	for _, causal := range []bool{true, false} {
		n := rows
		if !causal {
			n += 3
		}
		q, k, vt := make([]float32, rows*d), make([]float32, n*d), make([]float32, n*d)
		for j, s := range [][]float32{q, k, vt} {
			for i := range s {
				s[i] = float32(math.Sin(float64(i + j)))
			}
		}
		out := slices.Clone(q)
		Single(context.Background(), out, k, vt, d, causal)
		for i := range rows {
			var want [d]float64
			var sum float64
			for j := range n {
				if causal && j > i {
					break
				}
				var score float64
				for p := range d {
					score += float64(q[i*d+p]) * float64(k[j*d+p])
				}
				weight := math.Exp(score / math.Sqrt(d))
				sum += weight
				for p := range d {
					want[p] += weight * float64(vt[p*n+j])
				}
			}
			for j, v := range want {
				if got := out[i*d+j]; !(math.Abs(float64(got)-v/sum) < 1e-5) {
					t.Fatalf("causal %t [%d,%d] = %v, want %v", causal, i, j, got, v/sum)
				}
			}
		}
	}
}
