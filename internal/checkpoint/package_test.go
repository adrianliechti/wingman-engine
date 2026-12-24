package checkpoint

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

func TestExportAffineMatchesCache(t *testing.T) {
	// Run one full conversion chunk and a partial chunk. Include a
	// nonzero source offset and exercise the independent INT8 planes.
	const rows, cols = 4097, 1024
	dir := t.TempDir()
	file := filepath.Join(dir, "matrix")
	raw := make([]byte, rows*cols*2+12)
	for i := range rows * cols {
		v := float32((i*7)%397-194) * 0.003
		binary.LittleEndian.PutUint16(raw[12+i*2:], toBF16(v))
	}
	if err := os.WriteFile(file, raw, 0600); err != nil {
		t.Fatal(err)
	}
	tensor := Tensor{DType: "BF16", Shape: []int{rows, cols}, File: file, Offset: 12, Size: int64(len(raw) - 12)}
	for _, e := range []Encoding{{4, 32}, {4, 64}, {8, 64}} {
		tensor.Q4Group64 = e.Bits == 4 && e.Group == 64
		cache := t.TempDir()
		want, err := tensor.Load(e.Bits, cache)
		if err != nil {
			t.Fatal(err)
		}
		for _, path := range []string{"", cache} {
			var got bytes.Buffer
			if err := tensor.writeAffine(context.Background(), &got, e.Bits, path, make([]byte, 65536)); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.Bytes(), want.Data) {
				t.Fatalf("%+v cache %q: incorrect streamed layout", e, path)
			}
		}
		want.Close()
	}
}

func TestPackageLayout(t *testing.T) {
	if shard, off := layout(1, shardLimit-1, 1); shard != 1 || off != shardLimit-1 {
		t.Fatal(shard, off)
	}
	if shard, off := layout(1, shardLimit-1, 2); shard != 2 || off != 0 {
		t.Fatal(shard, off)
	}
	dir := t.TempDir()
	for _, name := range []string{"config.json", "tokenizer.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	file := filepath.Join(dir, "source")
	data := make([]byte, 1<<20+4)
	data[0], data[4], data[len(data)-1] = 1, 2, 3
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	src := &Snapshot{Tensors: map[string]Tensor{
		"large": {File: file, Shape: []int{1024, 512}, Offset: 4, Size: 1 << 20, DType: "F16"},
		"bias":  {File: file, Shape: []int{1}, Size: 4, DType: "F32"},
	}}
	plan, err := PlanExport(dir, src, PackageInfo{Source: "fixture"}, nil, "")
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	if err := plan.Write(context.Background(), out, "", nil); err != nil {
		t.Fatal(err)
	}
	s, err := Open(out)
	if err != nil {
		t.Fatal(err)
	}
	matrix := s.Tensors["large"]
	if matrix.Offset != alignment || matrix.Size != 1<<20 || matrix.stored.checksum != crc32.ChecksumIEEE(data[4:]) {
		t.Fatal(matrix)
	}
	w, err := matrix.LoadMapped(4, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(w.Data, data[4:]) || w.Bits != 0 {
		t.Fatal("source matrix was converted")
	}
	if (runtime.GOOS == "linux" || runtime.GOOS == "darwin") && (runtime.GOARCH == "arm64" || runtime.GOARCH == "amd64") && alignment%int64(os.Getpagesize()) == 0 && !w.Mapped() {
		t.Fatal("eligible aligned weight was copied")
	}
	w.Close()
	if err := s.Verify(context.Background()); err != nil {
		t.Fatal(err)
	}

	// Recompute the ID to exercise structural checks independently of
	// checksum validation, including offsets into adjacent payloads.
	for _, bad := range []func(*manifest){
		func(m *manifest) { m.Version++ },
		func(m *manifest) { m.Table = "int3" },
		func(m *manifest) { m.ExpertBits = 4; m.ExpertGroupSize = 48 },
		func(m *manifest) { m.Tensors[1].Offset-- },
		func(m *manifest) { m.Tensors[1].Size-- },
		func(m *manifest) { m.Tensors[1].Name = "bias" },
		func(m *manifest) { m.Tensors[0].Shape = []int{-1} },
		func(m *manifest) { m.Tensors[0].Shape = []int{1 << 30, 1 << 30, 16} },
		func(m *manifest) { m.Tensors[0].Group = 32 },
		func(m *manifest) { m.Tensors[1].Encoding = Encoding{8, 32} },
		func(m *manifest) { m.Tensors[1].Shard++ },
		func(m *manifest) { m.Tensors[0].CRC = "bad" },
	} {
		m := plan.manifest
		m.Tensors = slices.Clone(m.Tensors)
		bad(&m)
		m.ID, err = m.id()
		if err != nil {
			t.Fatal(err)
		}
		raw, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(out, ManifestName), raw, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(out); err == nil {
			t.Fatalf("accepted malformed manifest %+v", m)
		}
	}
}

func TestTableINT4Rows(t *testing.T) {
	// Use the full 128-value width, a nonzero source offset, multiple
	// concurrent ranges and a short final chunk.
	const rows, cols = 4099, 128
	file := filepath.Join(t.TempDir(), "table")
	raw := make([]byte, 2*rows*cols+8)
	for i := range rows * cols {
		binary.LittleEndian.PutUint16(raw[8+2*i:], toBF16(float32(i%137-67)/64))
	}
	if err := os.WriteFile(file, raw, 0600); err != nil {
		t.Fatal(err)
	}
	table := Tensor{File: file, Offset: 8, Size: 2 * rows * cols, Shape: []int{rows, cols}, DType: "BF16"}
	ref, err := table.Load(4, "")
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	var buf bytes.Buffer
	if err := table.writeTable4(context.Background(), &buf, make([]byte, 2048*cols*2)); err != nil {
		t.Fatal(err)
	}
	if buf.Len() != rows*80 || TableRowBytes4(cols) != 80 || TableRowBytes4(cols-1) != 0 {
		t.Fatalf("unexpected INT4 table size %d", buf.Len())
	}
	var a, b [cols]float32
	for i := range rows {
		w := Weight{Rows: 1, Cols: cols, Bits: 4, Data: buf.Next(80)}
		w.Row(a[:], 0)
		ref.Row(b[:], i)
		if a != b {
			t.Fatalf("unexpected values in row %d", i)
		}
	}
}

func TestTableE4M3(t *testing.T) {
	for i := range 256 {
		v := E4M3(byte(i))
		if i&127 == 127 {
			if !math.IsNaN(float64(v)) {
				t.Fatal(i, v)
			}
		} else if got := toE4M3(v); int(got) != i {
			t.Fatalf("%d decoded as %g, encoded as %d", i, v, got)
		}
	}
	for v, code := range map[float32]byte{
		1: 56, -1: 184, 448: 126, 500: 126, -500: 254,
		1.0625: 56, 1.1875: 58, 1.9375: 64,
		1.0 / 1024: 0, 3.0 / 1024: 2, 15.0 / 1024: 8,
	} {
		if got := toE4M3(v); got != code {
			t.Fatalf("%g encoded as %d, want %d", v, got, code)
		}
	}
}
