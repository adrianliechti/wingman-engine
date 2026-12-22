package normalization

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// RMS describes the gain convention and optional post-scale of an RMSNorm.
// Centered gains store an offset from one. A zero QueryScale skips scaling.
type RMS struct {
	Epsilon, QueryScale float32
	Centered            bool
}

func rmsScale(x []float32, eps float32) float32 {
	return float32(1 / math.Sqrt(float64(dense.Dot(x, x)/float32(len(x))+eps)))
}

// Row normalizes one head in place or into dst. A nil gain is unweighted.
func (r RMS) Row(dst, x, gain []float32) {
	scale := rmsScale(x, r.Epsilon)
	for i, v := range x {
		v *= scale
		if len(gain) != 0 {
			w := gain[i]
			if r.Centered {
				w += 1
			}
			v *= w
		}
		if r.QueryScale != 0 {
			v *= r.QueryScale
		}
		dst[i] = v
	}
}
