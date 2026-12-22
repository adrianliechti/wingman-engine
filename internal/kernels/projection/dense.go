// Package projection multiplies encoded weight rows by input vectors.
package projection

import (
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Dense projects x through len(dst) weight rows starting at first.
// The caller supplies one row of unpacking scratch per worker.
func Dense(dst, x []float32, w *checkpoint.Weight, first int, row []float32) {
	for i := range dst {
		w.Row(row, first+i)
		dst[i] = dense.Dot(row, x)
	}
}
