package convolution

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// CausalWeights folds weight normalization into a [row,tap,channel]
// projection. The stride-two transposed filter produces two output phases
// from the current and previous input rows, trimming the right padding.
func CausalWeights(w, gain []float32, in, out, size, stride int) []float32 {
	y := make([]float32, len(w))
	cols := in
	if stride > 1 {
		cols = out
	}
	dense.Parallel(len(gain), cols*size, func(i int) {
		row := w[i*cols*size:][:cols*size]
		var sum float64
		for _, v := range row {
			sum += float64(v) * float64(v)
		}
		scale := gain[i] / float32(math.Sqrt(max(1e-30, sum)))
		for j, v := range row {
			ch, tap := j/size, j%size
			idx := (i*size+tap)*in + ch
			if stride > 1 {
				// ConvTranspose weights are [input,output,kernel].
				taps := size / stride
				idx = ((tap%stride*out+ch)*taps+taps-1-tap/stride)*in + i
			}
			y[idx] = scale * v
		}
	})
	return y
}
