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

// The gate and up projections have independent global scales. Store
// their codes in the opposite order, with all scales in another shard.
func TestRoutedNVFP4(t *testing.T) {
	dir := t.TempDir()
	codes, scales := filepath.Join(dir, "codes"), filepath.Join(dir, "scales")
	data := append([]byte{0, 0, 0}, bytes.Repeat([]byte{0x22}, 32)...)
	data = append(data, bytes.Repeat([]byte{0x44}, 32)...)
	if err := os.WriteFile(codes, data, 0600); err != nil {
		t.Fatal(err)
	}
	meta := []byte{56, 56, 56, 56}
	for _, v := range []float32{2, 3, 5} {
		meta = binary.LittleEndian.AppendUint32(meta, math.Float32bits(v))
	}
	if err := os.WriteFile(scales, meta, 0600); err != nil {
		t.Fatal(err)
	}
	s := Snapshot{Tensors: make(map[string]Tensor)}
	for i, name := range []string{"gate_proj", "up_proj"} {
		base := "m.experts.0." + name
		s.Tensors[base+".weight"] = Tensor{File: codes, DType: "U8", Shape: []int{1, 32}, Offset: int64(35 - 32*i), Size: 32}
		s.Tensors[base+".weight_scale"] = Tensor{File: scales, DType: "F8_E4M3", Shape: []int{1, 4}, Size: 4}
		s.Tensors[base+".weight_scale_2"] = Tensor{File: scales, DType: "F32", Offset: int64(4 + 4*i), Size: 4}
		s.Tensors[base+".input_scale"] = Tensor{File: scales, DType: "F32", Offset: 12, Size: 4}
	}
	bank, err := s.RoutedNVFP4("m.experts.gate_up_proj", 1, 2, 64)
	if err != nil {
		t.Fatal(err)
	}
	full, err := bank.Load()
	if err != nil {
		t.Fatal(err)
	}
	files := make(NVFP4Files)
	defer files.Close()
	mapped, err := bank.Map(files)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]byte, 64)
	reads := []NVFP4Read{{&mapped.Projections[0], got[:32]}, {&mapped.Projections[1], got[32:]}}
	if err := ReadNVFP4Codes(reads); err != nil || !bytes.Equal(got, full.Data[:64]) {
		t.Fatalf("routed projections: %v %x", err, got)
	}
	reads[1].Dst = got[33:]
	if err := ReadNVFP4Codes(reads); err == nil {
		t.Fatal("accepted short destination")
	}
	for i, want := range []float32{4, 3} {
		for _, w := range []*Weight{mapped, full} {
			row := make([]float32, 64)
			w.Row(row, i)
			for _, v := range row {
				if v != want {
					t.Fatalf("row %d: expected %g, got %g", i, want, v)
				}
			}
		}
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
