package attention

import "github.com/adrianliechti/wingman-engine/internal/kernels/kv"

// Mix applies the probabilities in score order to the corresponding values.
func (c Cache) Mix(dst, probabilities, values, selection []float32) {
	for i := range dst {
		head := i / c.Dim
		offset := head/c.HeadsPerKV*c.Dim + i%c.Dim
		var sum float32
		for j := range c.Count {
			base := c.slot(j, selection) * c.Stride
			sum += probabilities[head*c.Count+j] * kv.Value(values, base+offset, c.Bits)
		}
		dst[i] = sum
	}
}
