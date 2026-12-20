//go:build !darwin || !cgo

package dense

// Row-major X times W-transpose, also used for attention score tiles.
func Multiply(dst, x, w []float32, m, n, k int) {
	Parallel(m, n*k, func(i int) {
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
