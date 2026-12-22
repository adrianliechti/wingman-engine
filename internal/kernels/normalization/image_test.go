package normalization

import (
	"slices"
	"testing"
)

func TestImageInPlace(t *testing.T) {
	for _, center := range []bool{false, true} {
		x := []float32{0, 0, -2, 2}
		if center {
			x = []float32{1, 1, 1, 5}
		}
		Image(x, x, []float32{3, 4}, 0, center)
		if want := []float32{0, 0, -3, 4}; !slices.Equal(x, want) {
			t.Errorf("center %t gave %v, want %v", center, x, want)
		}
	}
}
