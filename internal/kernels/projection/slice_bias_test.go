package projection

import (
	"slices"
	"testing"
)

func TestSliceBias(t *testing.T) {
	x := []float32{3, 4, 5, 6, 7, 8}
	bias := []float32{-1, -2, 3, 4, -5, 6}
	row := make([]float32, 2)
	for i, want := range [][]float32{{2, 2}, {8, 10}, {2, 14}} {
		SliceBias(row, x, bias, i*2)
		if !slices.Equal(row, want) {
			t.Fatalf("slice %d: %v", i, row)
		}
	}
}
