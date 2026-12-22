package attention

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

func TestRelative(t *testing.T) {
	const heads, d = 2, 3
	const pitch = heads * d
	rng := rand.New(rand.NewPCG(2, 5))
	floats := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32() - .5
		}
		return x
	}
	for _, n := range []int{1, 3, 63, 67, 128} {
		q, k, v := floats(n*pitch), floats(n*pitch), floats(n*pitch)
		p, u, b := floats((2*n-1)*pitch), floats(pitch), floats(pitch)
		want := make([]float32, len(q))
		for i := range n {
			for h := range heads {
				s := make([]float32, n)
				for j := range n {
					for a := h * d; a < (h+1)*d; a++ {
						x := q[i*pitch+a]
						s[j] += (x+u[a])*k[j*pitch+a] + (x+b[a])*p[(n-1+j-i)*pitch+a]
					}
					s[j] /= float32(math.Sqrt(d))
				}
				Softmax(s, s, n)
				for j, prob := range s {
					for a := h * d; a < (h+1)*d; a++ {
						want[i*pitch+a] += prob * v[j*pitch+a]
					}
				}
			}
		}
		Relative(context.Background(), q, k, v, p, u, b, heads, d)
		for i, x := range q {
			if !(math.Abs(float64(x-want[i])) < 1e-6) {
				t.Fatalf("n=%d at %d: got %g, want %g", n, i, x, want[i])
			}
		}
	}
}
