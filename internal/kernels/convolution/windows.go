package convolution

import "github.com/adrianliechti/wingman-engine/internal/dense"

// Windows writes one [channels, size] patch for each output position.
// Input is time-major. Positions outside the input contribute zero.
func Windows(dst, x []float32, channels, size, stride, dilation, first int) {
	width := channels * size
	dense.Parallel(len(dst)/width, width, func(row int) {
		output := dst[row*width:][:width]
		for tap := range size {
			at := (first + row*stride + tap*dilation) * channels
			if at < 0 || at >= len(x) {
				for c := range channels {
					output[c*size+tap] = 0
				}
				continue
			}
			for c, v := range x[at:][:channels] {
				output[c*size+tap] = v
			}
		}
	})
}
