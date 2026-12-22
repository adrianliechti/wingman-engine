// Package convolution applies time and spatial filters.
package convolution

import "github.com/adrianliechti/wingman-engine/internal/kernels/activation"

// Causal advances a four-tap filter with a SiLU activation. History holds
// the last 3*dilation input rows, with one channel per element of x.
func Causal(dst, history, x, weights []float32, pos, dilation int) {
	width := len(x)
	for i, v := range x {
		sum := v * weights[i*4+3]
		for k := 1; k <= 3 && k*dilation <= pos; k++ {
			slot := (pos - k*dilation) % (3 * dilation)
			sum += weights[i*4+3-k] * history[slot*width+i]
		}
		history[pos%(3*dilation)*width+i] = v
		dst[i] = activation.SiLU(sum)
	}
}
