package attention

import (
	"slices"
	"testing"
)

func TestSelectionAtCutoff(t *testing.T) {
	scores := []float32{-2, -2, 1, -4, -2}
	keys := make([]float32, 3)
	mask := make([]float32, len(scores)+1)
	SelectKeys(keys, scores)
	SelectBlocks(mask, scores, 3)
	if !slices.Equal(keys, []float32{0, 1, 2}) || !slices.Equal(mask, []float32{1, 1, 1, 0, 0, 1}) {
		t.Fatal(keys, mask)
	}
	SelectBlocks(mask, scores, len(scores))
	if !slices.Equal(mask, []float32{1, 1, 1, 1, 1, 1}) {
		t.Fatal(mask)
	}
}
