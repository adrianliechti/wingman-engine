package recurrent

import (
	"slices"
	"testing"
)

func TestDeltaSharedKey(t *testing.T) {
	history := []float32{1, 2}
	dst := make([]float32, 2)
	Delta(dst, history, []float32{2, 1, 5, 7}, []float32{.5, 1}, []float32{0, 0}, 1, 1, 2)
	if !slices.Equal(history, []float32{2.75, 4.5}) || !slices.Equal(dst, []float32{5.5, 9}) {
		t.Fatal(history, dst)
	}
}
