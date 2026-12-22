// Package embedding implements embedding operations over token rows.
package embedding

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

// PLE gates a shared per-layer embedding using one query and key per stream.
func PLE(dst, query, key, value []float32) {
	width := len(value)
	for j := range len(dst) / width {
		start := j * width
		z := dense.Dot(query[start:][:width], key[start:]) / float32(math.Sqrt(float64(width)))
		g := float32(0.5)
		if z != 0 {
			magnitude := math.Sqrt(max(1e-6, math.Abs(float64(z))))
			g = activation.Sigmoid(float32(math.Copysign(magnitude, float64(z))))
		}
		for i, v := range value {
			dst[start+i] = v * g
		}
	}
}
