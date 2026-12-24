package checkpoint

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestVisionMatrix(t *testing.T) {
	for _, tc := range []struct {
		kind  string
		bytes []byte
		a, b  float32
	}{
		{"I8", []byte{254, 3}, -1, 1.5},
		{"U8", []byte{0x41}, -1.5, 0},
		{"F8_E4M3", []byte{0xb8, 0x40}, -2, 4},
	} {
		s := Snapshot{Tensors: map[string]Tensor{}}
		dir := t.TempDir()
		put := func(key, kind string, cols int, data []byte) {
			path := filepath.Join(dir, key)
			if err := os.WriteFile(path, data, 0600); err != nil {
				t.Fatal(err)
			}
			s.Tensors["proj."+key] = Tensor{DType: kind, Shape: []int{1, cols}, File: path, Size: int64(len(data))}
		}
		if tc.kind == "U8" {
			put("weight_packed", "U8", 16, append(tc.bytes, make([]byte, 15)...))
			put("weight_min", "F16", 1, []byte{0, 0xc0})
		} else {
			put("weight", tc.kind, 32, append(tc.bytes, make([]byte, 30)...))
		}
		if _, err := s.VisionMatrix("proj", 1, 32); err == nil {
			t.Fatal("accepted missing scales")
		}
		if tc.kind == "F8_E4M3" {
			put("weight_scale_inv", "U8", 1, []byte{128})
		} else {
			put("weight_scale", "F16", 1, []byte{0, 0x38})
		}
		w, err := s.VisionMatrix("proj", 1, 32)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float32, w.Count)
		if err = w.Read(out, make([]byte, w.Bytes())); err != nil || out[0] != tc.a || out[1] != tc.b {
			t.Fatal(tc.kind, out, err)
		}
		half := make([]byte, 2*w.Count)
		if err = w.ReadBF16(half, make([]byte, w.Bytes())); err != nil || !w.Rounded() {
			t.Fatal(tc.kind, err)
		}
		again := make([]float32, w.Count)
		if decode(again, half, "BF16"); !slices.Equal(again, out) {
			t.Fatal(tc.kind, again, out)
		}
	}
}
