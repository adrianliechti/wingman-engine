package checkpoint

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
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

// The two shards interleave matrices and scales in a different order
// from the in-memory bank. One expert has its scale in the other shard.
func TestMXFP4ExpertOrder(t *testing.T) {
	const experts = 128
	dir := t.TempDir()
	files := [2]string{filepath.Join(dir, "a"), filepath.Join(dir, "b")}
	var shards [2][]byte
	s := Snapshot{Tensors: make(map[string]Tensor)}
	want := make([]byte, 17*experts)
	put := func(shard int, name string, v []byte) {
		data := &shards[shard]
		s.Tensors[name] = Tensor{File: files[shard], DType: "U8", Shape: []int{1, len(v)}, Offset: int64(len(*data)), Size: int64(len(v))}
		*data = append(*data, v...)
	}
	for i := experts - 1; i >= 0; i-- {
		name := fmt.Sprintf("experts.%d.up.weight", i)
		for j := 0; j < 16; j++ {
			want[16*i+j] = byte(i + j)
		}
		pos := 16*experts + i
		want[pos] = byte(255 - i)
		put(i%2, name, want[16*i:16*(i+1)])
		shard := i % 2
		if i == 0 {
			shard = 1
		}
		put(shard, name+"_scale", want[pos:pos+1])
	}
	for i, path := range files {
		if err := os.WriteFile(path, shards[i], 0600); err != nil {
			t.Fatal(err)
		}
	}
	bank, err := s.Experts("experts", "up", experts, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	dst := bytes.Repeat([]byte{0xff}, bank.Size())
	if err := bank.LoadInto(dst); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(dst, want) {
		t.Fatal("expert codes or scales out of order")
	}
	if err := os.Truncate(files[1], int64(len(shards[1])-1)); err != nil {
		t.Fatal(err)
	}
	if err := bank.LoadInto(dst); err == nil {
		t.Fatal("missing expert scale was ignored")
	}
}
