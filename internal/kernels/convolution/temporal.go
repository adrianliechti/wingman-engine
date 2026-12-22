package convolution

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Normalize1D folds weight normalization into a [row,tap,channel]
// projection. A transposed filter (stride > 1) emits stride consecutive
// frames at once. Output phase p gets tap p+padding-offset*stride from
// the input at the given offset. Thus both directions use Dilated1D.
func Normalize1D(w, gain []float32, in, out, size, stride int) ([]float32, int) {
	cols, taps := in, size
	pad := (size - stride) / 2
	if stride > 1 {
		cols = out
		radius := max(size-1-pad, stride-1+pad) / stride
		taps = 2*radius + 1
	}
	y := make([]float32, stride*out*taps*in)
	dense.Parallel(len(gain), cols*size, func(i int) {
		row := w[i*cols*size:][:cols*size]
		var sum float64
		for _, v := range row {
			sum += float64(v) * float64(v)
		}
		scale := gain[i] / float32(math.Sqrt(max(sum, 1e-30)))
		for c := range cols {
			for k, v := range row[c*size:][:size] {
				idx := (i*size+k)*in + c
				if stride > 1 {
					phase := (k - pad + stride*taps) % stride
					tap := taps/2 + (phase+pad-k)/stride
					idx = ((phase*out+c)*taps+tap)*in + i
				}
				y[idx] = scale * v
			}
		}
	})
	return y, taps
}

// Dilated1D lowers a batch of same-padded, odd-sized windows into a
// contiguous projection. Weights are [output, tap, input].
func Dilated1D(dst, buf, x, w []float32, in, out, size, dilation, start int) {
	n := len(dst) / out
	width := size * in
	buf = buf[:n*width]
	dense.Parallel(n, width, func(i int) {
		row := buf[i*width:][:width]
		base := start + i - size/2*dilation
		if dilation == 1 && base >= 0 && (base+size)*in <= len(x) {
			copy(row, x[base*in:])
			return
		}
		for k := range size {
			offset := (base + k*dilation) * in
			tap := row[k*in:][:in]
			if offset < 0 || offset >= len(x) {
				clear(tap)
			} else {
				copy(tap, x[offset:])
			}
		}
	})
	dense.Multiply(dst, buf, w, n, out, width)
}

// AddDepthwise adds the same-padded convolution of each independent
// channel to dst. Weights are [channel, tap].
func AddDepthwise(dst, x, w []float32, channels, size int) {
	n := len(x) / channels
	dense.Parallel(n, size*channels, func(i int) {
		row := dst[i*channels:][:channels]
		for k := range size {
			t := i + k - size/2
			if t < 0 || t >= n {
				continue
			}
			for j, v := range x[t*channels:][:channels] {
				row[j] += v * w[j*size+k]
			}
		}
	})
}
