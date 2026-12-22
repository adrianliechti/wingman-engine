package normalization

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// L2 normalizes one query or key using the same epsilon as the native kernel.
func L2(dst, x []float32) {
	scale := float32(1 / math.Sqrt(float64(dense.Dot(x, x)+1e-6)))
	for i, v := range x {
		dst[i] = v * scale
	}
}
