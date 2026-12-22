package experts

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

// ProjectIn applies the gate and up projections for a range of routed
// channels. Width is the number of hidden channels per expert.
func ProjectIn(dst, x, routes []float32, w *checkpoint.Weight, first, width int, gelu bool, row []float32) {
	for i := range dst {
		channel := first + i
		expert := int(routes[2*(channel/width)])
		offset := channel % width
		switch w.DType {
		case checkpoint.ExpertNVFP4Type, checkpoint.MXFP8Type:
			start := 2 * (expert*width + offset)
			w.Row(row, start)
			gate := dense.Dot(row, x)
			w.Row(row, start+1)
			dst[i] = inklingActivation(gate, dense.Dot(row, x))
		case checkpoint.MXFP4Type:
			w.Row(row, expert*width+offset)
			dst[i] = activation.SquaredReLU(dense.Dot(row, x))
		default:
			start := expert*2*width + offset
			w.Row(row, start)
			gate := dense.Dot(row, x)
			w.Row(row, start+width)
			if gelu {
				gate = activation.TanhGELU(gate)
			} else {
				gate = activation.SiLU(gate)
			}
			dst[i] = gate * dense.Dot(row, x)
		}
	}
}

// ProjectOut sums down projections in routing order. Each worker owns a
// disjoint slice of the result beginning at first.
func ProjectOut(dst, x, routes []float32, w *checkpoint.Weight, first, width int, row []float32) {
	clear(dst)
	for j := range len(routes) / 2 {
		start := int(routes[2*j])*width + first
		for i := range dst {
			w.Row(row, start+i)
			dst[i] += dense.Dot(row, x[j*len(row):]) * routes[2*j+1]
		}
	}
}

func inklingActivation(gate, up float32) float32 {
	return 4 * float32(math.Tanh(float64(gate/4))) * activation.Sigmoid(gate) * (25 * float32(math.Tanh(float64(up/25))))
}
