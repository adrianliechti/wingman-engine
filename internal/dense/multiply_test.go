package dense

import (
	"fmt"
	"testing"
)

func TestMultiply(t *testing.T) {
	// Integer-valued inputs keep sums exact on both the Go and Accelerate
	// paths. Exercise partial groups of rows and columns independently.
	for _, shape := range [][3]int{{1, 1, 4}, {1, 2048, 128}, {2, 3, 13}, {5, 8, 9}, {32, 31, 128}, {67, 130, 71}} {
		m, n, k := shape[0], shape[1], shape[2]
		x, w := make([]float32, m*k), make([]float32, n*k)
		for i := range x {
			x[i] = float32(i%23 - 8)
		}
		for i := range w {
			w[i] = float32(i%13 - 6)
		}
		dst := make([]float32, m*n)
		Multiply(dst, x, w, m, n, k)
		for i := range m {
			for j := range n {
				var want float32
				for p := range k {
					want += x[i*k+p] * w[j*k+p]
				}
				if got := dst[i*n+j]; got != want {
					t.Fatalf("%v [%d,%d] got %g, want %g", shape, i, j, got, want)
				}
			}
		}
	}
}

func BenchmarkMultiply(b *testing.B) {
	for _, shape := range [][3]int{{1, 1024, 1024}, {4, 768, 2816}, {23, 1536, 5376}, {128, 1536, 1024}} {
		m, n, k := shape[0], shape[1], shape[2]
		b.Run(fmt.Sprintf("%dx%dx%d", m, n, k), func(b *testing.B) {
			x, w, dst := make([]float32, m*k), make([]float32, n*k), make([]float32, m*n)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				Multiply(dst, x, w, m, n, k)
			}
		})
	}
}
