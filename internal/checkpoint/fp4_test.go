package checkpoint

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func TestFP4BlockScales(t *testing.T) {
	// Each code occurs in both nibble positions. Check signs, zero,
	// small exponents and the boundary between adjacent scale groups.
	want := []float32{0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6}
	for _, typ := range []string{MXFP4Type, NVFP4Type} {
		w := Weight{Rows: 2, Cols: 64, DType: typ, Data: make([]byte, 64)}
		for j := range w.Data {
			w.Data[j] = byte(j*2%16) | byte(j*2%16+1)<<4
		}
		scales := []float32{1, 1, 2, 2}
		if typ == MXFP4Type {
			w.Data = append(w.Data, 120, 125, 127, 128)
		} else {
			w.Data = append(w.Data, 0, 0, 0, 0, 0x40, 0x48, 0x01, 0x7e)
			w.Data = binary.LittleEndian.AppendUint32(w.Data, math.Float32bits(.5))
			w.Data = binary.LittleEndian.AppendUint32(w.Data, 0)
			scales = []float32{1, 2, 1.0 / 1024, 224}
		}
		row := make([]float32, 64)
		w.Row(row, 1)
		for i, s := range scales {
			ref := slices.Clone(want)
			for j := range ref {
				ref[j] *= s
			}
			if got := row[16*i : 16*i+16]; !slices.Equal(got, ref) {
				t.Fatalf("%s group %d: got %v want %v", typ, i, got, ref)
			}
		}
	}
}

func TestFP4BadLayout(t *testing.T) {
	s := Snapshot{Tensors: map[string]Tensor{}}
	if _, err := s.Experts("x", "up", 2, 64, 128); err == nil {
		t.Fatal("accepted missing expert scales")
	}
	if _, err := s.NVFP4("x", 64, 128); err == nil {
		t.Fatal("accepted missing NVFP4 scales")
	}
}
