package attention

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// IndexScore accumulates positive head scores for each key or pooled block.
// With no head weights, use the shared inverse square root scale.
func IndexScore(dst, queries, keys, weights []float32, heads, dim int) {
	scale := float32(1 / math.Sqrt(float64(dim)))
	for i := range dst {
		var score float32
		for h := range heads {
			v := max(0, dense.Dot(queries[h*dim:][:dim], keys[i*dim:]))
			if weights != nil {
				v *= weights[h]
			}
			score += v
		}
		if weights == nil {
			score *= scale
		}
		dst[i] = score
	}
}
