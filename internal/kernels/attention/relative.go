package attention

import (
	"context"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Relative replaces the queries with ESPnet-style multi-head attention.
// Positions are projected for distances n-1 through -(n-1). Gather only
// the valid diagonal window for each query instead of shifting a padded
// score matrix. Batches of queries keep temporary storage linear in n.
func Relative(ctx context.Context, q, k, v, pos, u, b []float32, heads, dim int) {
	width := heads * dim
	n := len(q) / width
	scale := float32(1 / math.Sqrt(float64(dim)))
	const tile = 64
	dense.Parallel(heads, n*n*dim, func(h int) {
		keys, vt := make([]float32, n*dim), make([]float32, dim*n)
		positions := make([]float32, (2*n-1)*dim)
		for i := range n {
			at := i*width + h*dim
			copy(keys[i*dim:][:dim], k[at:])
			for j, x := range v[at:][:dim] {
				vt[j*n+i] = x
			}
		}
		for i := range 2*n - 1 {
			copy(positions[i*dim:][:dim], pos[i*width+h*dim:])
		}
		queries, output := make([]float32, tile*dim), make([]float32, tile*dim)
		scores, rel := make([]float32, tile*n), make([]float32, tile*(n+tile))
		for start := 0; start < n; start += tile {
			if ctx.Err() != nil {
				return
			}
			m := min(n-start, tile)
			for i := range m {
				at := (start+i)*width + h*dim
				for j, x := range q[at:][:dim] {
					queries[i*dim+j] = x + u[h*dim+j]
					output[i*dim+j] = x + b[h*dim+j]
				}
			}
			dense.Multiply(scores, queries, keys, m, n, dim)
			pitch := n + m - 1
			dense.Multiply(rel, output, positions[(n-start-m)*dim:], m, pitch, dim)
			for i := range m {
				off := i*pitch + m - 1 - i
				for j, x := range rel[off:][:n] {
					scores[i*n+j] = (scores[i*n+j] + x) * scale
				}
			}
			Softmax(scores[:m*n], scores[:m*n], n)
			dense.Multiply(output, scores, vt, m, dim, n)
			for i := range m {
				copy(q[(start+i)*width+h*dim:][:dim], output[i*dim:])
			}
		}
	})
}
