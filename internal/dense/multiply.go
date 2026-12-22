//go:build !darwin || !cgo

package dense

// Multiply computes X times W-transpose. Divide columns among workers too
// so that short prompts and lightly routed experts can use multiple cores.
// A 4 by 4 tile reuses both inputs and keeps the scalar accumulation order.
func Multiply(dst, x, w []float32, m, n, k int) {
	const rows = 32
	groups := (n + 3) / 4
	Parallel(groups*((m+rows-1)/rows), 4*min(m, rows)*k, func(tile int) {
		col := (tile % groups) * 4
		i := (tile / groups) * rows
		end := min(i+rows, m)
		if n-col < 4 {
			for ; i < end; i++ {
				for j := col; j < n; j++ {
					b := w[j*k:][:k]
					var sum float32
					for p, v := range x[i*k:][:k] {
						sum += v * b[p]
					}
					dst[i*n+j] = sum
				}
			}
			return
		}
		a, b := w[col*k:][:k], w[(col+1)*k:][:k]
		c, d := w[(col+2)*k:][:k], w[(col+3)*k:][:k]
		for ; i+3 < end; i += 4 {
			var u0, v0, y0, z0 float32
			var u1, v1, y1, z1 float32
			var u2, v2, y2, z2 float32
			var u3, v3, y3, z3 float32
			x0, x1 := x[i*k:][:k], x[(i+1)*k:][:k]
			x2, x3 := x[(i+2)*k:][:k], x[(i+3)*k:][:k]
			for p := range x0 {
				u0 += a[p] * x0[p]
				u1 += a[p] * x1[p]
				u2 += a[p] * x2[p]
				u3 += a[p] * x3[p]
				v0 += b[p] * x0[p]
				v1 += b[p] * x1[p]
				v2 += b[p] * x2[p]
				v3 += b[p] * x3[p]
				y0 += c[p] * x0[p]
				y1 += c[p] * x1[p]
				y2 += c[p] * x2[p]
				y3 += c[p] * x3[p]
				z0 += d[p] * x0[p]
				z1 += d[p] * x1[p]
				z2 += d[p] * x2[p]
				z3 += d[p] * x3[p]
			}
			o0 := dst[i*n+col:][:4]
			o0[0], o0[1], o0[2], o0[3] = u0, v0, y0, z0
			o1 := dst[(i+1)*n+col:][:4]
			o1[0], o1[1], o1[2], o1[3] = u1, v1, y1, z1
			o2 := dst[(i+2)*n+col:][:4]
			o2[0], o2[1], o2[2], o2[3] = u2, v2, y2, z2
			o3 := dst[(i+3)*n+col:][:4]
			o3[0], o3[1], o3[2], o3[3] = u3, v3, y3, z3
		}
		for ; i < end; i++ {
			var u, v, y, z float32
			for p, value := range x[i*k:][:k] {
				u += a[p] * value
				v += b[p] * value
				y += c[p] * value
				z += d[p] * value
			}
			out := dst[i*n+col:][:4]
			out[0], out[1], out[2], out[3] = u, v, y, z
		}
	})
}
