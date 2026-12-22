package convolution

import (
	"math"
	"slices"
	"testing"
)

func TestNormalize1D(t *testing.T) {
	const in, out, n = 2, 3, 13
	x := make([]float32, n*in)
	for i := range x {
		x[i] = float32(i%5-2) / 3
	}
	for _, tc := range []struct{ size, stride, dilation int }{{3, 1, 1}, {7, 1, 5}, {16, 8, 1}, {11, 5, 1}, {7, 3, 1}} {
		size, stride := tc.size, tc.stride
		rows, cols := out, in
		if stride > 1 {
			rows, cols = in, out
		}
		w := make([]float32, in*out*size)
		for i := range w {
			w[i] = float32(i%9-4) / 8
		}
		gain := make([]float32, rows)
		for i := range gain {
			gain[i] = float32(i+1) * .2
		}
		weights, taps := Normalize1D(w, gain, in, out, size, stride)
		got, want := make([]float32, n*stride*out), make([]float32, n*stride*out)
		for i := 0; i < n; i += 4 {
			block := min(4, n-i)
			Dilated1D(got[i*stride*out:][:block*stride*out], make([]float32, block*taps*in), x, weights, in, stride*out, taps, tc.dilation, i)
		}
		// Direct scatter from each input frame in the checkpoint's layout.
		for r, g := range gain {
			filter := w[r*cols*size:][:cols*size]
			var norm float64
			for _, v := range filter {
				norm += float64(v * v)
			}
			for c := range cols {
				for i := range n {
					for k := range size {
						src, dst := c, r
						t := i + (size/2-k)*tc.dilation
						if stride > 1 {
							src, dst = r, c
							t = i*stride + k - (size-stride)/2
						}
						if t >= 0 && t < n*stride {
							want[t*out+dst] += x[i*in+src] * filter[c*size+k] * g / float32(math.Sqrt(norm))
						}
					}
				}
			}
		}
		for i, v := range got {
			if math.Abs(float64(v-want[i])) > 1e-6 {
				t.Fatalf("%+v [%d]: got %g want %g", tc, i, v, want[i])
			}
		}
	}
}

func TestDilatedWindows(t *testing.T) {
	x := []float32{1, 11, 2, 12, 3, 13, 4, 14, 5, 15}
	got := make([]float32, 18)
	Windows(got, x, 2, 3, 2, 2, -2)
	if want := []float32{0, 1, 3, 0, 11, 13, 1, 3, 5, 11, 13, 15, 3, 5, 0, 13, 15, 0}; !slices.Equal(got, want) {
		t.Fatal(got)
	}
	y := make([]float32, len(x))
	AddDepthwise(y, x, []float32{1, 0, -1, 0, 2, 0}, 2, 3)
	if want := []float32{-2, 22, -2, 24, -2, 26, -2, 28, 4, 30}; !slices.Equal(y, want) {
		t.Fatal(y)
	}
}
