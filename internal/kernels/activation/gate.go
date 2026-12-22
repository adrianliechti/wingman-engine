package activation

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Gate applies SwiGLU to rows of width channels. The product is formed
// before the division, matching the portable kernel. dst may alias gate.
func Gate(dst, gate, up []float32, width int) {
	dense.Parallel(len(gate)/width, width, func(i int) {
		for j := i * width; j < (i+1)*width; j++ {
			dst[j] = gate[j] * up[j] / float32(1+math.Exp(-float64(gate[j])))
		}
	})
}
