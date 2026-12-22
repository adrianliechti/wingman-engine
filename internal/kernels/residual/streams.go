// Package residual combines and updates residual streams.
package residual

import "github.com/adrianliechti/wingman-engine/internal/kernels/activation"

// MixStreams averages the gated channels of several contiguous streams.
func MixStreams(dst, streams, gates []float32, count int) {
	for i := range dst {
		var sum float32
		for j := range count {
			k := j*len(dst) + i
			sum += streams[k] * activation.Sigmoid(gates[k])
		}
		dst[i] = sum / float32(count)
	}
}

// Inject adds one update to each stream using its own gate.
func Inject(dst, update, gates []float32, divisor int) {
	for j, v := range gates {
		g := 2 * activation.Sigmoid(v/float32(divisor))
		row := dst[j*len(update):]
		for i, x := range update {
			row[i] += g * x
		}
	}
}
