//go:build (darwin || linux) && (arm64 || amd64)

package checkpoint

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"os"
	"path/filepath"
	"testing"
)

func TestMapCached(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "experts")
	tensor := Tensor{File: file, DType: "BF16", Shape: []int{8, 256, 1024}, Size: 4 << 20, Q4Group64: true}
	if err := os.WriteFile(file, make([]byte, tensor.Size), 0600); err != nil {
		t.Fatal(err)
	}
	path := tensor.cachePath(dir, 4, file)
	if tensor.MapCached(4, dir) != nil || tensor.MapCached(0, dir) != nil {
		t.Fatal("read-ahead loaded an uncached tensor")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("read-ahead created a pack")
	}
	want := Weight{Data: bytes.Repeat([]byte{0x37}, int(tensor.Bytes(4)))}
	if err := want.writeCache(path); err != nil {
		t.Fatal(err)
	}
	w := tensor.MapCached(4, dir)
	if w == nil {
		t.Fatal("valid cache miss")
	}
	defer w.Close()
	if !w.Mapped() || !w.Q4Group64 || w.Bits != 4 || w.Cols != 1024 || w.Rows != 2048 || !bytes.Equal(w.Data, want.Data) {
		t.Fatal("wrong mapping or weight layout")
	}
	// Replace the pack while the earlier reader still owns its mapping.
	path2 := path + ".new"
	if err := os.WriteFile(path2, append(want.Data, 0, 0, 0, 0), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path2, path); err != nil {
		t.Fatal(err)
	}
	if tensor.MapCached(4, dir) != nil || !bytes.Equal(w.Data, want.Data) {
		t.Fatal("corrupt replacement was used")
	}
}

func TestMappedCacheChecksum(t *testing.T) {
	// An exact MiB of packed values followed by scales and biases, so
	// validation must read past the first full buffer and cover the tail.
	const groups = (1 << 20) / (blockWidth / 2)
	body := make([]byte, groups*(blockWidth/2+8))
	body[0], body[len(body)-1] = 3, 5
	data := binary.LittleEndian.AppendUint32(body, crc32.ChecksumIEEE(body))
	path := filepath.Join(t.TempDir(), "weights.wq")
	check := func(data []byte, valid bool) {
		t.Helper()
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		w := Weight{Bits: 4}
		defer w.Close()
		if got := w.mapCache(path, len(body)); got != valid {
			t.Fatalf("mapCache returned %v, want %v", got, valid)
		}
	}
	check(data, true)
	for _, i := range []int{0, len(body) - 1, len(data) - 1} {
		data[i] ^= 1
		check(data, false)
		data[i] ^= 1
	}
	check(data[:len(data)-1], false)
	check(append(data, 0), false)
}

func TestLoadCPUSource(t *testing.T) {
	path := filepath.Join(t.TempDir(), "shard")
	// The safetensors header rarely ends on a page boundary.
	tensor := Tensor{File: path, DType: "BF16", Shape: []int{512, 1024}, Offset: int64(os.Getpagesize() + 118), Size: 1 << 20}
	data := make([]byte, tensor.Offset+tensor.Size)
	binary.LittleEndian.PutUint16(data[tensor.Offset:], 0x3f80)
	binary.LittleEndian.PutUint16(data[len(data)-2:], 0x4000)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	w, err := tensor.LoadCPU(0, "")
	if err != nil {
		t.Fatal(err)
	}
	if !w.Mapped() || !bytes.Equal(w.Data, data[tensor.Offset:]) {
		t.Error("incorrect source mapping")
	}
	w.Close()
	if w.Mapped() || w.Data != nil {
		t.Error("source still mapped after close")
	}
	if err := os.Truncate(path, int64(len(data)-1)); err != nil {
		t.Fatal(err)
	}
	if _, err := tensor.LoadCPU(0, ""); err == nil {
		t.Fatal("mapped truncated source")
	}
}
