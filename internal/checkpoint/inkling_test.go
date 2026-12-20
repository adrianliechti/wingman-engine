package checkpoint

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestInklingExperts(t *testing.T) {
	for _, format := range []string{ExpertNVFP4Type, MXFP8Type} {
		t.Run(format, func(t *testing.T) {
			name := filepath.Join(t.TempDir(), "expert")
			snapshot := &Snapshot{Tensors: make(map[string]Tensor)}
			var payload []byte
			put := func(key, dtype string, data []byte, shape ...int) {
				snapshot.Tensors[key] = Tensor{DType: dtype, Shape: shape, Size: int64(len(data)), Offset: int64(len(payload)), File: name}
				payload = append(payload, data...)
			}
			vals := func(v ...float32) []byte {
				var data []byte
				for _, x := range v {
					data = binary.LittleEndian.AppendUint32(data, math.Float32bits(x))
				}
				return data
			}
			var want []float32
			if format == ExpertNVFP4Type {
				// Low nibble is +1.5 and high nibble is -3. Scale per
				// 16 weights, followed by a different factor per expert.
				put("w", "U8", bytes.Repeat([]byte{0xd3}, 64), 2, 2, 16)
				put("w_scale", "F8_E4M3", bytes.Repeat([]byte{0x38, 0x40}, 4), 2, 2, 2)
				put("w_amax", "F32", vals(2, 8), 2)
				put("w_outer_scale_denominator", "F32", vals(4), 1)
				want = []float32{0.75, 0.75, 3, 3}
			} else {
				put("w", "F8_E4M3", bytes.Repeat([]byte{0x3c, 0xc4}, 64), 2, 2, 32)
				put("w_scale", "U8", []byte{126, 127, 128, 129}, 2, 2, 1)
				want = []float32{0.75, 1.5, 3, 6}
			}
			if err := os.WriteFile(name, payload, 0600); err != nil {
				t.Fatal(err)
			}
			p, err := snapshot.InklingExperts("w", 2, 2, 32)
			if err != nil {
				t.Fatal(err)
			}
			w, err := p.Load()
			if err != nil || w.DType != format || len(w.Data) != len(payload) {
				t.Fatalf("%v: %v", w, err)
			}
			if err = p.LoadInto(make([]byte, len(payload)-1)); err == nil {
				t.Fatal("accepted truncated buffer")
			}
			row := make([]float32, 32)
			for i, start := range want {
				w.Row(row, i)
				for j, v := range row {
					expected := start
					if j >= 16 && format == ExpertNVFP4Type {
						expected *= 2
					}
					if j%2 == 1 {
						expected *= -2
					}
					if v != expected {
						t.Fatalf("row %d column %d got %v, want %v", i, j, v, expected)
					}
				}
			}
			if format == ExpertNVFP4Type {
				clear(payload[len(payload)-4:])
				if err := os.WriteFile(name, payload, 0600); err != nil {
					t.Fatal(err)
				}
				if _, err = p.Load(); err == nil {
					t.Fatal("accepted zero denominator")
				}
			}
			delete(snapshot.Tensors, "w_scale")
			if _, err = snapshot.InklingExperts("w", 2, 2, 32); err == nil {
				t.Fatal("accepted missing scale")
			}
		})
	}
}
