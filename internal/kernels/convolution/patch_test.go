package convolution

import (
	"slices"
	"testing"
)

func TestPatches1D(t *testing.T) {
	// Stride two puts a center on each side of a window boundary.
	x := []float32{1, 11, 2, 12, 3, 13, 4, 14, 5, 15, 6, 16, 7, 17}
	want := []float32{
		0, 1, 2, 0, 11, 12,
		2, 3, 0, 12, 13, 0,
		4, 5, 6, 14, 15, 16,
		0, 7, 0, 0, 17, 0,
	}
	if got := Patches1D(x, 2, 2, 3); !slices.Equal(got, want) {
		t.Fatalf("Patches1D = %v, want %v", got, want)
	}
}

func TestPatches2D(t *testing.T) {
	// A tile crossing the row boundary between two upsampled pixels.
	x := []float32{1, 11, 2, 12}
	dst := make([]float32, 2*9*2)
	for i := range dst {
		dst[i] = -1
	}
	Patches2D(dst, x, 2, 1, 2, 2, 3)
	want := []float32{
		0, 0, 0, 0, 0, 0,
		2, 12, 2, 12, 0, 0,
		2, 12, 2, 12, 0, 0,
		0, 0, 1, 11, 1, 11,
		0, 0, 1, 11, 1, 11,
		0, 0, 0, 0, 0, 0,
	}
	if !slices.Equal(dst, want) {
		t.Fatalf("patches = %v, want %v", dst, want)
	}
}

func TestPack3x3(t *testing.T) {
	const in, out = 2, 3
	weights := make([]float32, out*in*9)
	for i := range weights {
		weights[i] = float32(i)
	}
	packed := Pack3x3(weights, in, out)
	for i, v := range packed {
		channel, tap, filter := i%in, i/in%9, i/(in*9)
		if want := weights[(filter*in+channel)*9+tap]; v != want {
			t.Fatalf("packed[%d] = %g, want %g", i, v, want)
		}
	}
}
