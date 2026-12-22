package experts

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

func TestProjectWorkerRange(t *testing.T) {
	w := &checkpoint.Weight{Rows: 8, Cols: 2, DType: "F32"}
	for _, v := range []float32{1, 0, 0, 1, 2, 0, 0, 2, 0, 1, 1, 0, 0, 3, 3, 0} {
		w.Data = binary.LittleEndian.AppendUint32(w.Data, math.Float32bits(v))
	}
	routes := []float32{1, .75, 0, .25}
	row := make([]float32, 2)
	dst := []float32{99, 0, 0, 0}
	// Start at the last channel of expert one and continue into expert zero.
	ProjectIn(dst[1:], []float32{2, -1}, routes, w, 1, 2, false, row)
	for i, want := range []float64{99, 12 / (1 + math.Exp(-2)), 8 / (1 + math.Exp(-2)), 2 / (1 + math.E)} {
		if diff := math.Abs(float64(dst[i]) - want); !(diff < 1e-6) {
			t.Errorf("channel %d = %g, want %g", i, dst[i], want)
		}
	}
	dst[3] = 99
	ProjectOut(dst[1:3], []float32{2, 4, 6, 8}, routes, w, 1, 4, row)
	if !slices.Equal(dst, []float32{99, 3.5, 12, 99}) {
		t.Fatalf("weighted down projection = %v", dst)
	}
}
