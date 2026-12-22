package attention

import (
	"slices"
	"testing"
)

func TestRoPEBatch(t *testing.T) {
	const rows, heads, kvHeads, dim, pos, theta = 3, 2, 1, 8, 7, 10000
	q := make([]float32, rows*heads*dim)
	k := make([]float32, rows*kvHeads*dim)
	for i := range q {
		q[i] = float32(i + 1)
	}
	for i := range k {
		k[i] = -float32(i + 1)
	}
	wantQ, wantK := slices.Clone(q), slices.Clone(k)
	for row := range rows {
		for h := range heads {
			RoPE(wantQ[(row*heads+h)*dim:][:dim], dim/2, dim/2, pos+row, theta, nil)
		}
		RoPE(wantK[row*dim:][:dim], dim/2, dim/2, pos+row, theta, nil)
	}
	RoPEBatch(q, k, heads, kvHeads, dim, pos, theta)
	if !slices.Equal(q, wantQ) || !slices.Equal(k, wantK) {
		t.Fatalf("batched rotation differs from single heads\nq = %v, want %v\nk = %v, want %v", q, wantQ, k, wantK)
	}
}
