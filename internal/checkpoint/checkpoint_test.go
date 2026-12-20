package checkpoint

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestHalf(t *testing.T) {
	for bits, want := range map[uint16]float32{0: 0, 0x3c00: 1, 0xc000: -2, 0x7bff: 65504, 0x400: 0x1p-14, 1: 0x1p-24, 0x8001: -0x1p-24} {
		if got := half(bits); got != want {
			t.Errorf("%x got %g, want %g", bits, got, want)
		}
	}
	if !math.IsInf(float64(half(0xfc00)), -1) || !math.IsNaN(float64(half(0x7fff))) {
		t.Fatal("special values")
	}
}

// Rounding an FP32 range endpoint to BF16 can move it slightly
// outside the representable INT4 interval. Interior points must still
// be within half a step of their nearest code.
func quantizationBound(w *Weight, index int, original float32) float64 {
	scale, bias := w.affine(index / w.groupSize())
	limit := float64(scale)/2 + 1e-6
	if w.Bits == 4 && (original < bias || original > bias+15*scale) {
		return limit + (math.Abs(float64(bias))+15*float64(scale))/255 + 1e-6
	}
	return limit
}

func TestBF16Rounding(t *testing.T) {
	for _, tc := range []struct {
		bits uint32
		want uint16
	}{
		{0x3f807fff, 0x3f80},
		{0x3f808000, 0x3f80}, // halfway to an odd significand
		{0x3f808001, 0x3f81},
		{0x3f818000, 0x3f82}, // halfway to an even significand
		{0xbf818000, 0xbf82},
		{0x80000000, 0x8000},
	} {
		if got := toBF16(math.Float32frombits(tc.bits)); got != tc.want {
			t.Errorf("BF16(%08x) = %04x, want %04x", tc.bits, got, tc.want)
		}
	}
}

func TestPackedLayouts(t *testing.T) {
	// Both matrices occupy a single 64-element block. Read the encoded
	// metadata independently so a matching reader/writer mistake fails.
	for _, bits := range []int{4, 8} {
		w := Weight{Rows: 1, Cols: 64, Bits: bits, Data: make([]byte, bits*8+8)}
		x := make([]float32, w.Cols)
		for i := range x {
			if bits == 8 {
				x[i] = float32(i%2)*63.75 - 1
			} else if i < 32 {
				x[i] = float32(i%16)*0.5 - 1
			} else {
				x[i] = float32(i%16)*16 + 8
			}
		}
		step := w.groupSize()
		for i := 0; i < len(x); i += step {
			if err := w.pack(i/step, x[i:i+step]); err != nil {
				t.Fatal(err)
			}
		}
		meta := binary.LittleEndian.Uint64(w.Data[bits*8:])
		switch bits {
		case 4:
			// Low code first, then (scale, bias) BF16 pairs for each group.
			if w.Data[0] != 0x10 || w.Data[31] != 0xfe || meta != 0x41004180bf803f00 {
				t.Fatalf("unexpected INT4 layout %x", w.Data)
			}
		case 8:
			// Preserve the original INT8 FP32 scales and offsets.
			if w.Data[0] != 0 || w.Data[63] != 255 || meta != 0xbf8000003e800000 {
				t.Fatalf("unexpected INT8 layout %x", w.Data)
			}
		}
		got := make([]float32, w.Cols)
		w.Row(got, 0)
		if !slices.Equal(got, x) {
			t.Fatalf("INT%d decoded %v, want %v", bits, got, x)
		}
	}
}

func TestPackFinite(t *testing.T) {
	w := Weight{Rows: 1, Cols: 64, Bits: 4, Data: make([]byte, 40)}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(-1)), math.MaxFloat32} {
		var x [32]float32
		for i := range x {
			x[i] = v
		}
		if err := w.pack(0, x[:]); err == nil {
			t.Errorf("accepted non-finite BF16 metadata from %g", v)
		}
	}
}

func TestSharedShardCache(t *testing.T) {
	root, cache := t.TempDir(), t.TempDir()
	real, link := filepath.Join(root, "data"), filepath.Join(root, "models")
	if err := testmodel.Random(real); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	direct, err := Open(real)
	if err != nil {
		t.Fatal(err)
	}
	alias, err := Open(link)
	if err != nil {
		t.Fatal(err)
	}
	for name, src := range direct.Tensors {
		if !src.Packed(4) {
			continue
		}
		via := alias.Tensors[name]
		if via.File != src.File || via.legacyFile == "" || via.legacyFile == via.File {
			t.Fatal("shard identity changed through the directory link")
		}
		load := func(src Tensor) {
			t.Helper()
			w, err := src.Load(4, cache)
			if err != nil {
				t.Fatal(err)
			}
			w.Close()
		}
		load(via)
		load(src)
		canonical := src.cachePath(cache, 4, src.File)
		legacy := via.cachePath(cache, 4, via.legacyFile)
		if _, err := os.Stat(legacy); !os.IsNotExist(err) {
			t.Fatal("created a second packed copy for the alias")
		}
		// Simulate a pre-migration cache with only the alias key.
		if err := os.Rename(canonical, legacy); err != nil {
			t.Fatal(err)
		}
		before, err := os.Stat(legacy)
		if err != nil {
			t.Fatal(err)
		}
		load(via)
		load(src)
		if after, err := os.Stat(canonical); err != nil || !os.SameFile(before, after) {
			t.Fatal("repacked a valid legacy entry")
		}
		return
	}
	t.Fatal("fixture has no packable tensor")
}

func TestAffineAndCache(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "weights")
	var data []byte
	for i := range 128 {
		x := float32(i-31) / 10
		if i >= 64 {
			x = -2
		}
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(x))
	}
	if err := os.WriteFile(file, data, 0644); err != nil {
		t.Fatal(err)
	}
	src := Tensor{Shape: []int{2, 64}, DType: "F32", File: file, Size: int64(len(data))}
	raw, err := src.Load(0, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, bits := range []int{4, 8} {
		cache := t.TempDir()
		load := func() *Weight {
			t.Helper()
			w, err := src.Load(bits, cache)
			if err != nil {
				t.Fatal(err)
			}
			return w
		}
		w := load()
		for row := range 2 {
			a, b := make([]float32, 64), make([]float32, 64)
			raw.Row(a, row)
			w.Row(b, row)
			for i, v := range b {
				if math.Abs(float64(v-a[i])) > quantizationBound(w, row*64+i, a[i]) {
					t.Fatalf("bits %d value %d: got %g, want %g", bits, i, v, a[i])
				}
			}
		}
		files, err := filepath.Glob(filepath.Join(cache, "*.wq"))
		if err != nil || len(files) != 1 {
			t.Fatal(files, err)
		}
		contents, err := os.ReadFile(files[0])
		if err != nil {
			t.Fatal(err)
		}
		if int64(len(contents)) != src.Bytes(bits)+4 {
			t.Fatal("incorrect byte estimate")
		}
		if !slices.Equal(load().Data, w.Data) {
			t.Fatal("cache hit mismatch")
		}
		if err := os.WriteFile(files[0], append(contents, 0), 0600); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(load().Data, w.Data) {
			t.Fatal("invalid cache was not repaired")
		}
		info, err := os.Stat(files[0])
		if err != nil || info.Size() != int64(len(contents)) {
			t.Fatal("cache with trailing data was accepted")
		}
		contents[0] ^= 255
		if err := os.WriteFile(files[0], contents, 0600); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(load().Data, w.Data) {
			t.Fatal("corrupt cache used")
		}
		src.Modified++
		load()
		files, _ = filepath.Glob(filepath.Join(cache, "*.wq"))
		if len(files) != 2 {
			t.Fatal("source change did not invalidate cache")
		}
	}
}

func TestInvalidShard(t *testing.T) {
	for _, header := range []string{
		`{"x":{"dtype":"BF16","shape":[5],"data_offsets":[0,8]}}`,
		`{"x":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}}`,
		`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`,
		`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}`,
		`{"x":{"dtype":"F32","shape":[9223372036854775807,2],"data_offsets":[0,8]}}`,
	} {
		dir := t.TempDir()
		data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		data = append(data, []byte(header)...)
		data = append(data, make([]byte, 8)...)
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), data, 0644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(dir); err == nil {
			t.Errorf("accepted %s", header)
		}
	}
}

func TestMissingShard(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir, "model-00002-of-00002.safetensors")); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("accepted missing shard")
	}
	path := filepath.Join(dir, "model.safetensors.index.json")
	if err := os.WriteFile(path, []byte(`{"weight_map":{"x":"../x.safetensors"}}`), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("accepted shard path traversal")
	}
}

func TestExpertCache(t *testing.T) {
	// Exercise multiple conversion workers and the mapped-cache path.
	dir := t.TempDir()
	file := filepath.Join(dir, "experts")
	data := make([]byte, 8*256*1024*2)
	for i := 0; i < len(data); i += 2 {
		binary.LittleEndian.PutUint16(data[i:], uint16(math.Float32bits(float32(i%251)/251)>>16))
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	tensor := Tensor{Shape: []int{8, 256, 1024}, DType: "BF16", File: file, Size: int64(len(data))}
	ordinary := tensor.cachePath(dir, 4, file)
	for _, tc := range []struct {
		bits int
		wide bool
	}{{4, false}, {4, true}, {8, false}} {
		bits := tc.bits
		tensor.Q4Group64 = tc.wide
		if tc.wide && tensor.cachePath(dir, bits, file) == ordinary {
			t.Fatal("INT4 group layouts share a cache key")
		}
		raw, err := tensor.Load(0, "")
		if err != nil {
			t.Fatal(err)
		}
		for pass := range 2 {
			w, err := tensor.LoadMapped(bits, dir)
			if err != nil {
				t.Fatal(err)
			}
			if tc.wide && (w.groupSize() != 64 || len(w.Data) != 8*256*1024/64*36) {
				t.Fatalf("group %d, %d bytes", w.groupSize(), len(w.Data))
			}
			if w.Rows != 8*256 || w.Cols != 1024 {
				t.Fatal(w.Rows, w.Cols)
			}
			for _, row := range []int{0, 255, 256, 1023, 2047} {
				actual, original := make([]float32, 1024), make([]float32, 1024)
				w.Row(actual, row)
				raw.Row(original, row)
				for j, x := range actual {
					if math.Abs(float64(x-original[j])) > quantizationBound(w, row*1024+j, original[j]) {
						t.Fatalf("pass %d row %d col %d got %f want %f", pass, row, j, x, original[j])
					}
				}
			}
			w.Close()
		}
	}
}
