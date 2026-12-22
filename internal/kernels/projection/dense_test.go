package projection

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

func TestDense(t *testing.T) {
	w := &checkpoint.Weight{DType: "BF16", Rows: 3, Cols: 2}
	for _, v := range []float32{0, 0, 1, -2, 3, 4} {
		w.Data = binary.LittleEndian.AppendUint16(w.Data, uint16(math.Float32bits(v)>>16))
	}
	dst := make([]float32, 2)
	Dense(dst, []float32{2, -1}, w, 1, make([]float32, 2))
	if !slices.Equal(dst, []float32{4, 2}) {
		t.Fatalf("rows starting at 1 = %v", dst)
	}
}
