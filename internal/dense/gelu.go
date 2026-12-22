package dense

import "math"

func GELU(x []float32, approx bool) {
	Parallel((len(x)+1023)/1024, 1024, func(i int) {
		for j := i * 1024; j < min((i+1)*1024, len(x)); j++ {
			v := float64(x[j])
			if approx {
				x[j] = float32(0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v))))
			} else {
				x[j] = float32(0.5 * v * (1 + math.Erf(v/math.Sqrt2)))
			}
		}
	})
}
