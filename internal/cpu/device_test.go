package cpu

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

func TestDeviceLoRA(t *testing.T) {
	path := filepath.Join(t.TempDir(), "matrix")
	var data []byte
	for _, v := range []float32{1, 0, 0, 1, 2, 1, 1, -1} {
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	matrix := func(start, m, n int) checkpoint.Visual {
		t.Helper()
		s := checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{"x": {File: path, DType: "F32", Shape: []int{m, n}, Offset: int64(4 * start), Size: int64(4 * m * n)}}}
		w, err := s.Visual("x", m, n)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}
	base := matrix(0, 2, 2)
	adapter := checkpoint.Adapter{A: matrix(4, 1, 2), B: matrix(6, 2, 1), Rank: 1}
	var cache checkpoint.FloatCache
	d := NewEncoderDevice(&cache)
	defer d.Close()
	x := []float32{1, 3, -2, 2}
	got := make([]float32, len(x))
	if err := d.LoRA(got, x, base, adapter, 2, 2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []float32{6, -2, -4, 4}) {
		t.Fatal(got)
	}
	cache.ReleaseScratch()
	d.SetContext(context.Background())
	if d.low != nil || d.delta != nil {
		t.Fatal("adapter scratch retained between requests")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := d.Project(got, x, base, 2, 2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, x) {
		t.Fatal("adapter modified the base projection", got)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	d.SetContext(ctx)
	if err := d.LoRA(got, x, base, adapter, 2, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
