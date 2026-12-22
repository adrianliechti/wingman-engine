package recurrent

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

// GDP decays each state once and applies the ordered rank-one updates
// for the token before projecting onto its query.
func GDP(dst, history, qkv, decay, beta []float32, dim, values, steps int) {
	queryWidth := len(dst) / values * dim
	scale := float32(1 / math.Sqrt(float64(dim)))
	for r := range dst {
		h := r / values
		state := history[r*dim:][:dim]
		for j := range state {
			state[j] *= decay[h]
		}
		for u := range steps {
			part := h*steps + u
			k := qkv[queryWidth+part*dim:][:dim]
			target := qkv[queryWidth*(steps+1)+part*values+r%values]
			delta := (target - dense.Dot(k, state)) * activation.Sigmoid(beta[part])
			for j := range state {
				state[j] += delta * k[j]
			}
		}
		dst[r] = dense.Dot(state, qkv[h*dim:]) * scale
	}
}
