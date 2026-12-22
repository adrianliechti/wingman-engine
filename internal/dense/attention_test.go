package dense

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
		Attention(context.Background(), out, k, vt, d, causal)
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

func TestGroupedAttention(t *testing.T) {
	// Cover a partial query tile, history, a partial key tile where some
	// rows are entirely masked, and bidirectional image blocks.
	const rows, dim, heads, kv = 69, 4, 6, 2
	for _, tc := range []struct {
		keys, window int
		causal       bool
	}{
		{rows, 0, true}, {rows + 5, 17, true}, {rows + 45, 34, false},
		{2055, 0, true}, {4151, 2053, true}, {2147, 0, false},
	} {
		q := make([]float32, rows*heads*dim)
		k, v := make([]float32, tc.keys*kv*dim), make([]float32, tc.keys*kv*dim)
		for i := range q {
			q[i] = float32(math.Sin(float64(i) * 3))
		}
		for i := range k {
			k[i] = float32(math.Cos(float64(i) * 5))
			v[i] = float32(math.Sin(float64(i) * 7))
			if i/(kv*dim) == 2048 {
				k[i] *= 18
			} // move the peak between blocks
		}
		got := slices.Clone(q)
		GroupedAttention(context.Background(), got, k, v, heads, kv, dim, tc.window, .5, tc.causal)
		for i := range rows * heads {
			next := tc.keys - rows + i/heads + 1
			from, end := 0, tc.keys
			if tc.causal {
				end = next
			}
			if tc.window > 0 {
				from = max(0, next-tc.window)
			}
			var total float64
			var acc [dim]float64
			for j := from; j < end; j++ {
				base := (j*kv + (i%heads)/(heads/kv)) * dim
				var score float64
				for p := range dim {
					score += float64(q[i*dim+p]) * float64(k[base+p])
				}
				weight := math.Exp(score * .5)
				total += weight
				for p := range dim {
					acc[p] += weight * float64(v[base+p])
				}
			}
			for p, w := range acc {
				y := got[i*dim+p]
				if !(math.Abs(float64(y)-w/total) < 1e-5) {
					t.Fatalf("%+v row %d[%d]: got %v want %v", tc, i, p, y, w/total)
				}
			}
		}
	}
}
