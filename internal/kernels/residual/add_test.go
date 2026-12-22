package residual

import (
	"slices"
	"testing"
)

func TestGatedAdd(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	y := []float32{1, 2, -1, -2}
	GatedAdd(x, y, []float32{2, .5})
	if want := []float32{3, 3, 1, 3}; !slices.Equal(x, want) {
		t.Fatalf("gated = %v, want %v", x, want)
	}
	GatedAdd(x, y, nil)
	if want := []float32{4, 5, 0, 1}; !slices.Equal(x, want) {
		t.Fatalf("ungated = %v, want %v", x, want)
	}
}
