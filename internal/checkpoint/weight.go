package checkpoint

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

// Weight holds either raw floating point rows or packed unsigned affine
// groups. Data is the exact on-disk and device layout. Packed codes
// (low nibble first for INT4) precede their scales and offsets.
type Weight struct {
	Rows, Cols int
	DType      string
	Bits       int
	Q4Group64  bool
	Data       []byte
	// Native holds CPU-only matrices that are already converted to
	// row-major FP32 at load time (for example, a transposed Conv1D).
	Native []float32
	// Projections borrow the CPU or expert cache's read-only shard
	// mappings instead of materializing an entire routed bank in Data.
	Projections []NVFP4Projection

	mapping []byte
}

// Close releases any mapped cache pages. No weight data may be read after Close.
func (w *Weight) Close() {
	if w.mapping != nil {
		unmapCache(w.mapping)
		*w = Weight{}
	}
}
func (w *Weight) Mapped() bool { return w.mapping != nil }

type loadMode uint8

const (
	copyWeight loadMode = iota
	preferMapping
	cpuMapping
	mappingOnly
)

func (t Tensor) Load(bits int, cache string) (*Weight, error) {
	return t.load(bits, cache, copyWeight)
}

// LoadMapped shares packed cache pages with the OS for large matrices.
func (t Tensor) LoadMapped(bits int, cache string) (*Weight, error) {
	return t.load(bits, cache, preferMapping)
}

// LoadCPU also maps large source matrices. A CPU runner can then read
// checkpoints larger than RAM without allocating a copy of every shard.
// Unaligned source slices cannot back Metal's page-aligned buffers.
func (t Tensor) LoadCPU(bits int, cache string) (*Weight, error) {
	return t.load(bits, cache, cpuMapping)
}

// MapCached validates an existing pack for read-ahead. On a miss the
// caller can still use LoadMapped to read or build it in the usual order.
func (t Tensor) MapCached(bits int, cache string) *Weight {
	if t.stored == nil && (cache == "" || !t.Packed(bits)) {
		return nil
	}
	w, _ := t.load(bits, cache, mappingOnly)
	return w
}

func (t Tensor) load(bits int, cache string, mode loadMode) (*Weight, error) {
	if !t.Float() && t.StoredBits() == 0 || len(t.Shape) < 1 || len(t.Shape) > 3 || t.Size <= 0 {
		return nil, fmt.Errorf("unsupported weight %s %v", t.DType, t.Shape)
	}
	w := &Weight{DType: t.DType, Rows: 1, Cols: t.Shape[len(t.Shape)-1]}
	for _, d := range t.Shape[:len(t.Shape)-1] {
		w.Rows *= d
	}
	f, err := os.Open(t.File)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	src := io.NewSectionReader(f, t.Offset, t.Size)
	if t.stored != nil {
		w.Bits, w.Q4Group64 = t.stored.Bits, t.stored.Bits == 4 && t.stored.Group == 64
		aligned := t.Offset%int64(os.Getpagesize()) == 0
		if mode != copyWeight && len(t.Shape) > 1 && t.Size >= 1<<20 && (mode == cpuMapping || aligned) && w.mapSource(f, t.Offset, t.Size, mode != cpuMapping) {
			if !validMapping(f, t.Offset, w.Data, t.stored.checksum) {
				w.Close()
				return nil, fmt.Errorf("package checksum mismatch in %s at offset %d", filepath.Base(t.File), t.Offset)
			}
			return w, nil
		}
		if mode == mappingOnly {
			return nil, nil
		}
		w.Data = make([]byte, t.Size)
		if _, err := io.ReadFull(src, w.Data); err != nil {
			return nil, err
		}
		return w, t.VerifyBytes(w.Data)
	}
	if !t.Packed(bits) {
		if mode == cpuMapping && len(t.Shape) > 1 && t.Size >= 1<<20 && w.mapSource(f, t.Offset, t.Size, false) {
			return w, nil
		}
		w.Data = make([]byte, t.Size)
		_, err = io.ReadFull(src, w.Data)
		return w, err
	}
	w.Bits = bits
	w.Q4Group64 = bits == 4 && t.Q4Group64
	groups := w.Rows * w.Cols / w.groupSize()
	size := int(t.Bytes(bits))
	var path, readPath string
	if cache != "" {
		// A content-addressed HF snapshot is immutable. Also include the mtime
		// and layout for local snapshots replaced in place.
		abs, err := filepath.Abs(t.File)
		if err != nil {
			return nil, err
		}
		path = t.cachePath(cache, bits, abs)
		readPath = path
		// Link an existing pack to the canonical key without copying it.
		// With a read-only cache, keep using the original key on a miss.
		if t.legacyFile != "" {
			if _, err := os.Stat(path); os.IsNotExist(err) {
				old := t.cachePath(cache, bits, t.legacyFile)
				if mode == mappingOnly {
					readPath = old
				} else if err := os.Link(old, path); err != nil && !os.IsExist(err) {
					readPath = old
				}
			}
		}
		if mode != copyWeight && w.mapCache(readPath, size) {
			return w, nil
		}
	}
	if mode == mappingOnly {
		return nil, nil
	}
	w.Data = make([]byte, size)
	if readPath != "" && w.readCache(readPath) {
		return w, nil
	}
	if err = w.convert(src, groups); err != nil {
		return nil, err
	}
	if path != "" {
		if err = w.writeCache(path); err != nil {
			return nil, err
		}
		if mode == preferMapping || mode == cpuMapping {
			w.mapCache(path, size)
		}
	}
	return w, nil
}

func (t Tensor) cachePath(cache string, bits int, abs string) string {
	layout := "affine-v1"
	if bits == 4 {
		layout = "affine-q4-bf16-ls-v3"
		if t.Q4Group64 {
			layout += "-g64"
		}
	}
	id := sha256.Sum256([]byte(fmt.Sprintf("%s %d %d %v %s %d %d %s", layout, bits, blockWidth, t.Shape, t.DType, t.Modified, t.Offset, abs)))
	return filepath.Join(cache, fmt.Sprintf("%x.wq", id))
}

// Workers own disjoint group ranges and never share a packed byte.
// Scratch space is bounded independently of the number of experts.
func (w *Weight) convert(src io.ReaderAt, groups int) error {
	nval := w.groupSize()
	size := int(width(w.DType)) * nval
	workers := min(6, 1+groups/32768)
	convert := func(start, end int) error {
		buf := make([]byte, min(end-start, 4096)*size)
		for i := start; i < end; {
			n := min(len(buf)/size, end-i)
			if _, err := src.ReadAt(buf[:n*size], int64(i*size)); err != nil {
				return err
			}
			for j := range n {
				var x [blockWidth]float32
				decode(x[:nval], buf[j*size:], w.DType)
				if err := w.pack(i+j, x[:nval]); err != nil {
					return err
				}
			}
			i += n
		}
		return nil
	}
	return parallelRanges(groups, workers, convert)
}

// Wait for every range before the caller can close the source files
// or reuse the destination, including when a read failed.
func parallelRanges(n, workers int, run func(start, end int) error) error {
	workers = min(workers, runtime.GOMAXPROCS(0))
	if workers == 1 {
		return run(0, n)
	}
	var wg sync.WaitGroup
	errs := make([]error, workers)
	for k := range workers {
		wg.Add(1)
		go func() { defer wg.Done(); errs[k] = run(n*k/workers, n*(k+1)/workers) }()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// INT4 uses a BF16 scale and offset per 32 or 64 weights. INT8 uses
// separate FP32 planes per 64.
func (w *Weight) groupSize() int {
	if w.Bits == 4 && !w.Q4Group64 {
		return blockWidth / 2
	}
	return blockWidth
}

func (w *Weight) affine(group int) (float32, float32) {
	n := w.Rows * w.Cols
	if w.Bits == 4 {
		pair := binary.LittleEndian.Uint32(w.Data[n/2+4*group:])
		return math.Float32frombits(pair << 16), math.Float32frombits(pair & 0xffff0000)
	}
	meta := w.Data[n+group*4:]
	return math.Float32frombits(binary.LittleEndian.Uint32(meta)), math.Float32frombits(binary.LittleEndian.Uint32(meta[n/blockWidth*4:]))
}

// Round to nearest BF16, with ties to even.
func toBF16(x float32) uint16 {
	v := math.Float32bits(x)
	return uint16((v + 0x7fff + ((v >> 16) & 1)) >> 16)
}

// Refine a group by least squares. Alternate assigning codes
// and fitting x = bias + scale*code. Limit clipping at the extrema to
// half a step. No training data or inference-time operations are needed.
func fit4(x []float32, lo, scale float32) (float32, float32) {
	if scale == 0 {
		return 0, lo
	}
	b, s := float64(lo), float64(scale)
	n := float64(len(x))
	hi := b + 15*s
	for range 2 {
		var sum, xq, qsum, q2 float64
		inverse := 1 / s
		for _, v := range x {
			a := float64(v)
			q := float64(max(0, min(15, int((a-b)*inverse+0.5))))
			sum += a
			xq += a * q
			qsum += q
			q2 += q * q
		}
		den := n*q2 - qsum*qsum
		if den == 0 {
			break
		}
		s = max((hi-float64(lo))/16, (n*xq-sum*qsum)/den)
		b = max(hi-15.5*s, min(float64(lo)+0.5*s, (sum-s*qsum)/n))
	}
	return float32(s), float32(b)
}

func (w *Weight) pack(i int, x []float32) error {
	lo, hi := x[0], x[0]
	for _, v := range x[1:] {
		lo = min(lo, v)
		hi = max(hi, v)
	}
	levels := 1<<w.Bits - 1
	scale := (hi - lo) / float32(levels)
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return fmt.Errorf("non-finite group %d", i)
	}
	n := w.Rows * w.Cols
	if w.Bits == 4 {
		scale, lo = fit4(x, lo, scale)
		s, b := toBF16(scale), toBF16(lo)
		if s&0x7f80 == 0x7f80 || b&0x7f80 == 0x7f80 {
			return fmt.Errorf("INT4 metadata overflow in group %d", i)
		}
		binary.LittleEndian.PutUint32(w.Data[n/2+i*4:], uint32(s)|uint32(b)<<16)
		// Choose codes using exactly the parameters the kernels will read.
		scale = math.Float32frombits(uint32(s) << 16)
		lo = math.Float32frombits(uint32(b) << 16)
	} else {
		meta := w.Data[n+4*i:]
		binary.LittleEndian.PutUint32(meta, math.Float32bits(scale))
		binary.LittleEndian.PutUint32(meta[n/blockWidth*4:], math.Float32bits(lo))
	}
	size := len(x) * w.Bits / 8
	dst := w.Data[i*size:][:size]
	if scale == 0 {
		clear(dst)
		return nil
	}
	if w.Bits == 4 {
		for j := range dst {
			a := max(0, min(15, int((x[2*j]-lo)/scale+0.5)))
			b := max(0, min(15, int((x[2*j+1]-lo)/scale+0.5)))
			dst[j] = byte(a | b<<4)
		}
	} else {
		for j, v := range x {
			dst[j] = byte(min(255, int((v-lo)/scale+0.5)))
		}
	}
	return nil
}

// Row decodes into caller-owned scratch space.
func (w *Weight) Row(dst []float32, row int) {
	if w.Native != nil {
		copy(dst, w.Native[row*w.Cols:][:w.Cols])
		return
	}
	if w.DType == NVFP4Type || len(w.Projections) != 0 {
		w.nvRow(dst, row)
		return
	}
	if w.DType == ExpertNVFP4Type || w.DType == RoutedNVFP4Type || w.DType == MXFP8Type {
		w.expertRow(dst, row)
		return
	}
	if w.DType == MXFP4Type {
		w.mxRow(dst, row)
		return
	}
	if w.DType == FractionalType {
		w.fractionalRow(dst, row)
		return
	}
	if w.Bits == 0 {
		decode(dst, w.Data[row*w.Cols*int(width(w.DType)):], w.DType)
		return
	}
	step := w.groupSize()
	for i := 0; i < w.Cols; i += step {
		offset := row*w.Cols + i
		scale, bias := w.affine(offset / step)
		out := dst[i : i+step]
		if w.Bits == 4 {
			for j, v := range w.Data[offset/2:][:step/2] {
				out[2*j] = bias + scale*float32(v&15)
				out[2*j+1] = bias + scale*float32(v>>4)
			}
		} else {
			for j, v := range w.Data[offset:][:64] {
				out[j] = bias + scale*float32(v)
			}
		}
	}
}

func decode(dst []float32, src []byte, dtype string) {
	switch dtype {
	case "F32":
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[4*i:]))
		}
	case "BF16":
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(src[2*i:])) << 16)
		}
	case "F16":
		for i := range dst {
			dst[i] = half(binary.LittleEndian.Uint16(src[2*i:]))
		}
	}
}

func half(x uint16) float32 {
	sign := uint32(x&0x8000) << 16
	exp, frac := uint32(x>>10)&31, uint32(x&1023)
	switch exp {
	case 0:
		return math.Float32frombits(sign | math.Float32bits(float32(frac)*0x1p-24))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
	}
}

func (w *Weight) readCache(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || info.Size() != int64(len(w.Data))+4 {
		return false
	}
	if _, err = io.ReadFull(f, w.Data); err != nil {
		return false
	}
	var check uint32
	return binary.Read(f, binary.LittleEndian, &check) == nil && check == crc32.ChecksumIEEE(w.Data)
}

func (w *Weight) writeCache(path string) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".packing-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	sum := crc32.NewIEEE()
	dst := io.MultiWriter(f, sum)
	if _, err = dst.Write(w.Data); err != nil {
		return err
	}
	if err = binary.Write(f, binary.LittleEndian, sum.Sum32()); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
