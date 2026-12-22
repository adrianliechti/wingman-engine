package normalization

import "github.com/adrianliechti/wingman-engine/internal/kernels/activation"

// GatedRMS applies a sigmoid gate to a weighted, normalized head.
func GatedRMS(dst, x, gain, gate []float32, eps float32) {
	scale := rmsScale(x, eps)
	for i, v := range x {
		dst[i] = v * scale * (gain[i] * activation.Sigmoid(gate[i]))
	}
}
