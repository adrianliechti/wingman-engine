package experts

import (
	"slices"
	"testing"
)

func TestRoute(t *testing.T) {
	dst := make([]float32, 4)
	Route(dst, []float32{-1, 2, 2, 2}, []float32{1, 2, 3, 4})
	if !slices.Equal(dst, []float32{1, 1, 2, 1.5}) {
		t.Fatalf("tied logits with post-softmax gains = %v", dst)
	}
	// The bias changes the winners, but both contributions have equal weight.
	MistralRoute(dst, []float32{1, 0, 0}, []float32{0, 1, 2}, 3)
	if !slices.Equal(dst, []float32{2, 1.5, 1, 1.5}) {
		t.Fatalf("biased routing = %v", dst)
	}
}
