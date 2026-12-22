package normalization

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Image writes either RMSNorm or mean-centered LayerNorm. gain holds the
// effective scale and may already include the diffusion timestep modulation.
// Decoder pixels use zero epsilon, so clamp the variance before taking its root.
func Image(out, x, gain []float32, epsilon float32, center bool) {
	h := len(gain)
	dense.Parallel(len(x)/h, h, func(i int) {
		row := x[i*h:][:h]
		var mean, sum float32
		if center {
			for _, v := range row {
				mean += v
			}
			mean /= float32(h)
		}
		for _, v := range row {
			sum += (v - mean) * (v - mean)
		}
		inv := float32(1 / math.Sqrt(max(float64(sum/float32(h)+epsilon), 1e-30)))
		dst := out[i*h:][:h]
		for j, v := range row {
			dst[j] = (v - mean) * inv * gain[j]
		}
	})
}
