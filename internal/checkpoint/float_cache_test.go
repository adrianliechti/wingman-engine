package checkpoint

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestFloatCacheStreamsOverBudget(t *testing.T) {
	const count = 8193
	file := filepath.Join(t.TempDir(), "floats")
	raw := make([]byte, 4*count)
	binary.LittleEndian.PutUint32(raw, math.Float32bits(23))
	if err := os.WriteFile(file, raw, 0600); err != nil {
		t.Fatal(err)
	}
	p := Visual{value: Tensor{File: file, DType: "F32", Shape: []int{count}, Size: int64(len(raw))}, Count: count}
	cache := FloatCache{bytes: 2 << 30}
	x, err := cache.Read(p)
	if err != nil || len(x) != count || x[0] != 23 || len(cache.values) != 0 {
		t.Fatal(len(x), len(cache.values), err)
	}
	cache.ReleaseScratch()
	if cache.raw != nil || cache.scratch != nil {
		t.Fatal("retained streamed weights")
	}
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	if _, err := cache.Read(p); !os.IsNotExist(err) {
		t.Fatal(err)
	}
}
