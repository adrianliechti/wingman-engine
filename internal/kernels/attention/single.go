package attention

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Single replaces a single head's queries with softmax(QKᵀ/√d)V.
// Keys may include a cached prefix. Values are transposed for dense.Multiply.
// Causal attention is used for text and requires equal query and key counts.
func Single(ctx context.Context, q, k, vt []float32, d int, causal bool) {
	rows, n := len(q)/d, len(k)/d
	scale := float32(1 / math.Sqrt(float64(d)))
	const tile = 64
	scores := make([]float32, min(tile, rows)*n)
	for start := 0; start < rows; start += tile {
		if ctx.Err() != nil {
			return
		}
		count := min(tile, rows-start)
		dense.Multiply(scores, q[start*d:], k, count, n, d)
		for i := range count {
			row := scores[i*n:][:n]
			if causal {
				clear(row[start+i+1:])
				row = row[:start+i+1]
			}
			peak := slices.Max(row)
			var sum float32
			for j, a := range row {
				row[j] = float32(math.Exp(float64((a - peak) * scale)))
				sum += row[j]
			}
			for j := range row {
				row[j] /= sum
			}
		}
		dense.Multiply(q[start*d:], scores, vt, count, d, n)
	}
}
