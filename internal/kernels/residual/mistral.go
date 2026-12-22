package residual

import "github.com/adrianliechti/wingman-engine/internal/kernels/activation"

// MistralRead combines streams with a single learned gate per stream.
func MistralRead(dst, streams, gates []float32) {
	clear(dst)
	for j, v := range gates {
		gain := activation.Sigmoid(v)
		for i := range dst {
			dst[i] += gain * streams[j*len(dst)+i]
		}
	}
}

// MistralWrite discounts each stream before applying the update.
func MistralWrite(dst, update, gates, retention []float32) {
	for j, v := range gates {
		gain, keep := 2*activation.Sigmoid(v), 1-0.1*activation.Sigmoid(-retention[j])
		row := dst[j*len(update):]
		for i, x := range update {
			row[i] = keep*row[i] + gain*x
		}
	}
}
