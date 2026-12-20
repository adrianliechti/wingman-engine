//go:build !darwin || !cgo

package vision

// Row-major X times W-transpose, also used for attention score tiles.
func multiply(dst, x, w []float32, m, n, k int) {
	parallel(m, n*k, func(i int) {
		a := x[i*k:][:k]
		for j := range n {
			b := w[j*k:][:k]
			var sum float32
			for p, v := range a {
				sum += v * b[p]
			}
			dst[i*n+j] = sum
		}
	})
}
