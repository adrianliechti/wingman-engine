// Package checkpoint reads local Hugging Face safetensors snapshots.
// Reading metadata never maps or loads the tensor payloads.
package checkpoint

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

type Tensor struct {
	DType                  string  `json:"dtype"`
	Shape                  []int   `json:"shape"`
	Offsets                []int64 `json:"data_offsets"`
	File                   string  `json:"-"`
	Offset, Size, Modified int64   `json:"-"`
	Q4Group64              bool    `json:"-"` // use one affine pair per 64 INT4 values instead of two
	stored                 *storedWeight
	legacyFile             string // pre-migration cache key for a symlinked snapshot
}

type Snapshot struct {
	Tensors map[string]Tensor
	Shards  int
	Size    int64
	Package *PackageInfo
}

// Open accepts single files and Transformers, Mistral and Diffusers indexes.
func Open(dir string) (*Snapshot, error) {
	if _, err := os.Lstat(filepath.Join(dir, ManifestName)); err == nil {
		return openPackage(dir)
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	var index struct {
		Weights map[string]string `json:"weight_map"`
	}
	var files []string
	for _, base := range []string{"model", "consolidated", "diffusion_pytorch_model"} {
		name := base + ".safetensors"
		buf, err := os.ReadFile(filepath.Join(dir, name+".index.json"))
		if err == nil {
			if err = json.Unmarshal(buf, &index); err != nil || len(index.Weights) == 0 {
				return nil, fmt.Errorf("invalid %s index", name)
			}
			for _, f := range index.Weights {
				if filepath.Base(f) != f || !strings.HasSuffix(f, ".safetensors") {
					return nil, fmt.Errorf("invalid shard name %q", f)
				}
				files = append(files, f)
			}
			slices.Sort(files)
			files = slices.Compact(files)
			break
		}
		if !os.IsNotExist(err) {
			return nil, err
		}
		if _, err = os.Stat(filepath.Join(dir, name)); err == nil {
			files = []string{name}
			break
		}
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("missing safetensors file or index in %s", dir)
	}
	s := &Snapshot{Tensors: make(map[string]Tensor), Shards: len(files)}
	for _, name := range files {
		if err := s.readShard(filepath.Join(dir, name), index.Weights); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	if index.Weights != nil && len(index.Weights) != len(s.Tensors) {
		return nil, fmt.Errorf("index refers to missing tensors")
	}
	return s, nil
}

// OpenShard reads an explicitly requested companion such as mtp.safetensors
// independently of the target checkpoint's index and tensor names.
func OpenShard(path string) (*Snapshot, error) {
	s := &Snapshot{Tensors: make(map[string]Tensor), Shards: 1}
	if err := s.readShard(path, nil); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

func (s *Snapshot) readShard(path string, index map[string]string) error {
	// A shared snapshot may be reached through the project, the user's
	// home or a mounted data volume. Resolve once per shard, including
	// individual file links in a Hugging Face download cache.
	abs, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	file, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return err
	}
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	var n int64
	if err = binary.Read(f, binary.LittleEndian, &n); err != nil {
		return err
	}
	if n < 2 || n > 100_000_000 || n > st.Size()-8 {
		return fmt.Errorf("invalid header length %d", n)
	}
	header := make([]byte, n)
	if _, err = io.ReadFull(f, header); err != nil {
		return err
	}
	var fields map[string]json.RawMessage
	if err = json.Unmarshal(header, &fields); err != nil {
		return err
	}
	delete(fields, "__metadata__")
	if len(fields) == 0 {
		return fmt.Errorf("empty shard")
	}
	var ranges [][2]int64
	for name, raw := range fields {
		var t Tensor
		if err = json.Unmarshal(raw, &t); err != nil {
			return err
		}
		if _, ok := s.Tensors[name]; ok || (index != nil && index[name] != filepath.Base(path)) {
			return fmt.Errorf("duplicate or misplaced tensor %q", name)
		}
		if len(t.Offsets) != 2 || t.Offsets[0] < 0 || t.Offsets[1] < t.Offsets[0] || t.Offsets[1] > st.Size()-8-n {
			return fmt.Errorf("invalid offsets for %q", name)
		}
		t.File, t.Offset, t.Size, t.Modified = file, 8+n+t.Offsets[0], t.Offsets[1]-t.Offsets[0], st.ModTime().UnixNano()
		if file != abs {
			t.legacyFile = abs
		}
		elems := int64(1)
		for _, d := range t.Shape {
			if d < 0 || (d > 0 && elems > math.MaxInt64/int64(d)) {
				return fmt.Errorf("invalid shape for %q", name)
			}
			elems *= int64(d)
		}
		if b := width(t.DType); b != 0 && (t.Size%b != 0 || t.Size/b != elems) {
			return fmt.Errorf("wrong byte count for %q", name)
		}
		s.Tensors[name] = t
		s.Size += t.Size
		ranges = append(ranges, [2]int64{t.Offsets[0], t.Offsets[1]})
	}
	slices.SortFunc(ranges, func(a, b [2]int64) int { return slices.Compare(a[:], b[:]) })
	var end int64
	for _, r := range ranges {
		if r[0] != end {
			return fmt.Errorf("gap or overlap in tensor data")
		}
		end = r[1]
	}
	if end != st.Size()-8-n {
		return fmt.Errorf("unindexed trailing data")
	}
	return nil
}

func width(dtype string) int64 {
	switch dtype {
	case "BF16", "F16", "U16", "I16":
		return 2
	case "F32", "U32", "I32":
		return 4
	case "F64", "U64", "I64":
		return 8
	case "U8", "I8", "BOOL", "F8_E4M3", "F8_E5M2":
		return 1
	}
	return 0
}

func (t Tensor) Float() bool {
	return t.StoredBits() == 0 && (t.DType == "F32" || t.DType == "F16" || t.DType == "BF16")
}

// Kernels pack complete 64-value blocks along each matrix row.
const blockWidth = 64

func (t Tensor) Packed(bits int) bool {
	return t.stored == nil && (bits == 4 || bits == 8) && t.Eligible()
}

// Eligible reports whether the original shape and scalar type can be packed.
func (t Tensor) Eligible() bool {
	return (t.Float() || t.StoredBits() != 0) && (len(t.Shape) == 2 || len(t.Shape) == 3) && t.Shape[len(t.Shape)-1]%blockWidth == 0
}
func (t Tensor) Bytes(bits int) int64 {
	if !t.Packed(bits) {
		return t.Size
	}
	metadata := int64(8)
	if bits == 4 && t.Q4Group64 {
		metadata = 4
	}
	return t.Size / width(t.DType) / blockWidth * (blockWidth*int64(bits)/8 + metadata)
}

func (s *Snapshot) Bytes(bits int) int64 {
	var n int64
	for _, t := range s.Tensors {
		n += t.Bytes(bits)
	}
	return n
}
