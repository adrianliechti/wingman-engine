package recurrent

import "testing"

func TestGDPOrderedUpdates(t *testing.T) {
	// After decay, the state goes through 1, 2, 2, 3.5 before projection.
	history := []float32{2}
	dst := make([]float32, 1)
	GDP(dst, history, []float32{2, 1, 2, 1, 3, 4, 5}, []float32{.5}, []float32{0, 0, 0}, 1, 1, 3)
	if history[0] != 3.5 || dst[0] != 7 {
		t.Fatal(history, dst)
	}
}
