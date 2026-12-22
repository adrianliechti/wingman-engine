package activation

// HeadGate applies one sigmoid gate per channel. Interleaved inputs hold
// alternating query and gate heads, starting with a query.
func HeadGate(dst, x, gates []float32, width int, interleaved bool) {
	for h := range len(dst) / width {
		gate := h
		if interleaved {
			gate = 2*h + 1
		}
		for i := range width {
			dst[h*width+i] = x[h*width+i] * Sigmoid(gates[gate*width+i])
		}
	}
}
