package activation

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Snake is the periodic activation before each HiFT residual convolution.
// Alpha holds one learned frequency per channel.
func Snake(dst, x, alpha []float32) {
	dense.Parallel(len(x)/len(alpha), len(alpha)*10, func(i int) {
		at := i * len(alpha)
		for j, a := range alpha {
			v := x[at+j]
			s := float32(math.Sin(float64(a * v)))
			dst[at+j] = v + s*s/(a+1e-9)
		}
	})
}
