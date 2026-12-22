package residual

import "github.com/adrianliechti/wingman-engine/internal/dense"

// Add sums two rows and applies the output scale. A nonzero stride
// broadcasts the first stride elements of y over the wider row.
func Add(dst, x, y []float32, stride int, scale float32) {
	for i := range dst {
		j := i
		if stride != 0 {
			j = i % stride
		}
		dst[i] = (x[i] + y[j]) * scale
	}
}

// GatedAdd adds y into x. An optional gate is shared across rows.
func GatedAdd(x, y, gate []float32) {
	if len(gate) == 0 {
		for i, v := range y {
			x[i] += v
		}
		return
	}
	dense.Parallel(len(y)/len(gate), len(gate), func(i int) {
		row := x[i*len(gate):]
		for j, v := range y[i*len(gate):][:len(gate)] {
			row[j] += v * gate[j]
		}
	})
}
