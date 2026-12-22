package recurrent

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

// Delta performs one gated delta update. The state is transposed so
// each value channel's key vector is contiguous.
func Delta(dst, history, qkv, decay, beta []float32, dim, keyWidth, headsPerKey int) {
	scale := float32(1 / math.Sqrt(float64(dim)))
	for r := range dst {
		h := r / dim
		start := h / headsPerKey * dim
		q := qkv[start:][:dim]
		k := qkv[keyWidth+start:][:dim]
		state := history[r*dim:][:dim]
		for j := range state {
			state[j] *= decay[h]
		}
		delta := (qkv[2*keyWidth+r] - dense.Dot(state, k)) * activation.Sigmoid(beta[h])
		for j := range state {
			state[j] += delta * k[j]
		}
		dst[r] = dense.Dot(state, q) * scale
	}
}
