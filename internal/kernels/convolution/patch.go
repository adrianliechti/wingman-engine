package convolution

import "github.com/adrianliechti/wingman-engine/internal/dense"

// Patches1D gathers three taps per channel with zero padding at every
// window boundary. Rows are packed in channel-major, then tap order.
func Patches1D(x []float32, channels, stride, window int) []float32 {
	n := len(x) / channels
	rows := (n + stride - 1) / stride
	cols := make([]float32, rows*channels*3)
	for i := range rows {
		center := i * stride
		for j := range 3 {
			t := center - 1 + j
			if t < 0 || t >= n || t/window != center/window {
				continue
			}
			for c, v := range x[t*channels:][:channels] {
				cols[(i*channels+c)*3+j] = v
			}
		}
	}
	return cols
}

// Pack3x3 converts OIHW filters to OHWI so each patch can copy complete
// pixels from a channels-last feature map.
func Pack3x3(weight []float32, in, out int) []float32 {
	k := 9 * in
	packed := make([]float32, len(weight))
	dense.Parallel(out, k, func(o int) {
		for i := range in {
			for j, v := range weight[o*k+9*i:][:9] {
				packed[o*k+j*in+i] = v
			}
		}
	})
	return packed
}

// Patches2D gathers a tile of 3x3 neighborhoods for Pack3x3 filters.
// Start counts output pixels after nearest-neighbor upsampling by step.
func Patches2D(dst, x []float32, width, height, channels, step, start int) {
	w, h := width*step, height*step
	k := 9 * channels
	for i := range len(dst) / k {
		px, py := (start+i)%w, (start+i)/w
		for j := range 9 {
			sx, sy := px+j%3-1, py+j/3-1
			pixel := dst[i*k+j*channels:][:channels]
			if sx < 0 || sx >= w || sy < 0 || sy >= h {
				clear(pixel)
			} else {
				copy(pixel, x[((sy/step)*width+sx/step)*channels:])
			}
		}
	}
}
