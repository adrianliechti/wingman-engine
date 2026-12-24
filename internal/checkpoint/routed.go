package checkpoint

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
)

const RoutedNVFP4Type = "routed_nvfp4"

// RoutedNVFP4 joins ModelOpt's separate projections in the same row order
// as the original Qwen4 and Gemma banks. Each gate, up and down matrix
// keeps its own scale, including when the two first projections are fused.
type RoutedNVFP4 struct {
	matrices           []*NVFP4
	rows, cols, stride int
}

func (s *Snapshot) RoutedNVFP4(name string, experts, rows, cols int) (*RoutedNVFP4, error) {
	if experts < 1 || experts > 512 || rows < 1 || cols < 1 || cols%64 != 0 || experts > math.MaxUint32/rows/cols {
		return nil, fmt.Errorf("%s: invalid routed NVFP4 dimensions", name)
	}
	base, suffix, ok := strings.Cut(name, ".experts.")
	if !ok {
		return nil, fmt.Errorf("%s: invalid expert bank name", name)
	}
	projections := []string{"down_proj"}
	switch suffix {
	case "gate_up_proj":
		if rows%2 != 0 {
			return nil, fmt.Errorf("%s: unequal gate and up rows", name)
		}
		projections = []string{"gate_proj", "up_proj"}
	case "down_proj":
	default:
		return nil, fmt.Errorf("%s: unsupported NVFP4 projection", name)
	}
	r := &RoutedNVFP4{rows: experts * rows, cols: cols, stride: rows * cols / len(projections)}
	for i := range experts {
		for _, projection := range projections {
			prefix := fmt.Sprintf("%s.experts.%d.%s", base, i, projection)
			f, err := s.ModelOptNVFP4(prefix, rows/len(projections), cols)
			if err != nil {
				return nil, err
			}
			r.matrices = append(r.matrices, f)
		}
	}
	return r, nil
}

func (r *RoutedNVFP4) Format() string { return RoutedNVFP4Type }

// NVFP4Files owns one mapping per source shard. Keep the same open file
// for direct reads into Metal's shared buffers, even after a path changes.
type NVFP4Files map[string]*nvShard

type nvShard struct {
	Weight
	file *os.File
}

func (m NVFP4Files) Close() {
	for _, shard := range m {
		shard.Close()
		shard.file.Close()
	}
	clear(m)
}

type NVFP4Projection struct {
	Codes, Blocks, Global, Input []byte
	file                         *os.File
	offset                       int64
}

// NVFP4Read describes one selected projection and its disjoint code slot.
type NVFP4Read struct {
	Projection *NVFP4Projection
	Dst        []byte
}

// ReadNVFP4Codes batches independent reads into shared device memory.
// On macOS this avoids serial page faults across a cold mapping. CPU row
// access and device uploads on CUDA still use Codes.
func ReadNVFP4Codes(reads []NVFP4Read) error {
	if len(reads) == 0 {
		return nil
	}
	return parallelRanges(len(reads), min(6, len(reads)), func(start, end int) error {
		for _, read := range reads[start:end] {
			p := read.Projection
			if len(read.Dst) != len(p.Codes) {
				return fmt.Errorf("incorrect NVFP4 code buffer size")
			}
			if p.file == nil {
				copy(read.Dst, p.Codes)
			} else if _, err := p.file.ReadAt(read.Dst, p.offset); err != nil {
				return err
			}
		}
		return nil
	})
}

func (m NVFP4Files) view(t Tensor) ([]byte, error) {
	w := m[t.File]
	if w == nil {
		f, err := os.Open(t.File)
		if err != nil {
			return nil, err
		}
		st, err := f.Stat()
		if err != nil {
			f.Close()
			return nil, err
		}
		w = &nvShard{file: f}
		if !w.mapSource(f, 0, st.Size(), false) {
			// Mapping can be unavailable on the CPU reference platform.
			defer f.Close()
			b := make([]byte, t.Size)
			_, err := f.ReadAt(b, t.Offset)
			return b, err
		}
		m[t.File] = w
	}
	if t.Offset < 0 || t.Size <= 0 || t.Offset > int64(len(w.Data))-t.Size {
		return nil, fmt.Errorf("truncated NVFP4 shard %s", t.File)
	}
	return w.Data[t.Offset:][:t.Size:t.Size], nil
}

// Map keeps the projections in source order and faults in their weight
// codes only when the router selects them. Close files after the last use.
func (r *RoutedNVFP4) Map(files NVFP4Files) (*Weight, error) {
	w := &Weight{DType: r.Format(), Rows: r.rows, Cols: r.cols, Projections: make([]NVFP4Projection, len(r.matrices))}
	for i, f := range r.matrices {
		p := &w.Projections[i]
		fields := [...]*[]byte{&p.Codes, &p.Blocks, &p.Global, &p.Input}
		for j, t := range [...]Tensor{f.codes, f.blocks, f.global, f.input} {
			data, err := files.view(t)
			if err != nil {
				return nil, err
			}
			if err := checkNVFP4(t.DType, data); err != nil {
				return nil, fmt.Errorf("NVFP4 projection %d: %w", i, err)
			}
			*fields[j] = data
		}
		if shard := files[f.codes.File]; shard != nil {
			p.file, p.offset = shard.file, f.codes.Offset
		}
	}
	return w, nil
}

func (r *RoutedNVFP4) Size() int {
	return r.rows*r.cols/2 + r.rows*r.cols/16 + 4 + 8*len(r.matrices)
}

// ScaleBuffer initializes the stride and reserves both scale planes for
// one device bank. The expert cache updates them as it reassigns slots.
func (r *RoutedNVFP4) ScaleBuffer() []byte {
	meta := make([]byte, 4+8*len(r.matrices))
	binary.LittleEndian.PutUint32(meta, uint32(r.stride))
	return meta
}

func (r *RoutedNVFP4) Load() (*Weight, error) {
	w := &Weight{DType: r.Format(), Rows: r.rows, Cols: r.cols, Data: make([]byte, r.Size())}
	return w, r.LoadInto(w.Data)
}

func (r *RoutedNVFP4) LoadInto(dst []byte) error {
	if len(dst) != r.Size() {
		return fmt.Errorf("incorrect routed NVFP4 buffer size")
	}
	// The first four planes match the existing expert dot product:
	// codes, block scales, stride in elements, then one global per stride.
	// Input scales follow the globals and are unused in weight-only math.
	n := r.rows * r.cols
	blocks := dst[n/2:]
	meta := blocks[n/16:]
	binary.LittleEndian.PutUint32(meta, uint32(r.stride))
	scales := meta[4:]
	inputs := scales[4*len(r.matrices):]
	files := make(nvFiles)
	defer files.close()
	for i, f := range r.matrices {
		err := f.read(files, dst[i*r.stride/2:], blocks[i*r.stride/16:], scales[4*i:], inputs[4*i:])
		if err != nil {
			return fmt.Errorf("NVFP4 projection %d: %w", i, err)
		}
	}
	return nil
}
