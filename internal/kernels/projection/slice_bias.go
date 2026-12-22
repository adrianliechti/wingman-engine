package projection

// SliceBias copies a range of a fused projection into one query or KV row.
func SliceBias(dst, x, bias []float32, offset int) {
	for i := range dst {
		dst[i] = x[offset+i] + bias[offset+i]
	}
}
