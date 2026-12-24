package checkpoint

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
)

const (
	ExpertNVFP4Type = "expert_nvfp4"
	MXFP8Type       = "mxfp8"
)

// InklingExperts preserves the checkpoint's interleaved gate/up rows.
// The first twenty layers use an FP32 factor per expert on top of NVFP4
// block scales. The last four use E4M3 codes with E8M0 block scales.
type InklingExperts struct {
	codes, scales, max, denom Tensor
	experts, rows, cols       int
}

func (s *Snapshot) InklingExperts(name string, experts, rows, cols int) (*InklingExperts, error) {
	if experts < 1 || rows < 1 || cols < 1 || cols%32 != 0 || experts > math.MaxUint32/rows/cols || rows*cols%64 != 0 {
		return nil, fmt.Errorf("%s: invalid expert dimensions", name)
	}
	b := &InklingExperts{s.Tensors[name], s.Tensors[name+"_scale"], s.Tensors[name+"_amax"], s.Tensors[name+"_outer_scale_denominator"], experts, rows, cols}
	shape := func(t Tensor, dtype string, dims ...int) bool { return t.DType == dtype && slices.Equal(t.Shape, dims) }
	if shape(b.codes, "U8", experts, rows, cols/2) && shape(b.scales, "F8_E4M3", experts, rows, cols/16) &&
		shape(b.max, "F32", experts) && shape(b.denom, "F32", 1) {
		return b, nil
	}
	if shape(b.codes, "F8_E4M3", experts, rows, cols) && shape(b.scales, "U8", experts, rows, cols/32) && b.max.DType == "" && b.denom.DType == "" {
		return b, nil
	}
	return nil, fmt.Errorf("%s: expected NVFP4 or MXFP8 experts [%d %d %d] and scales", name, experts, rows, cols)
}
func (b *InklingExperts) Format() string {
	if b.codes.DType == "U8" {
		return ExpertNVFP4Type
	}
	return MXFP8Type
}
func (b *InklingExperts) Size() int {
	return int(b.codes.Size + b.scales.Size + b.denom.Size + b.max.Size)
}
func (b *InklingExperts) Load() (*Weight, error) {
	w := &Weight{Rows: b.experts * b.rows, Cols: b.cols, DType: b.Format(), Data: make([]byte, b.Size())}
	return w, b.LoadInto(w.Data)
}
func (b *InklingExperts) LoadInto(dst []byte) error {
	if len(dst) != b.Size() {
		return fmt.Errorf("incorrect Inkling expert buffer size")
	}
	buf := dst
	for _, t := range []Tensor{b.codes, b.scales, b.denom, b.max} {
		if t.DType == "" {
			break
		}
		f, err := os.Open(t.File)
		if err != nil {
			return err
		}
		_, err = f.ReadAt(dst[:t.Size], t.Offset)
		f.Close()
		if err != nil {
			return err
		}
		dst = dst[t.Size:]
	}
	if b.Format() == ExpertNVFP4Type {
		// Replace the denominator with the logical stride in elements. The
		// remaining words are a table of factors indexed by expert ID.
		tail := buf[b.codes.Size+b.scales.Size:]
		denom := math.Float32frombits(binary.LittleEndian.Uint32(tail))
		if !(denom > 0 && denom <= math.MaxFloat32) {
			return fmt.Errorf("invalid NVFP4 outer scale")
		}
		binary.LittleEndian.PutUint32(tail, uint32(b.rows*b.cols))
		for i := range b.experts {
			cell := tail[4*(i+1):]
			factor := math.Float32frombits(binary.LittleEndian.Uint32(cell)) / denom
			if !(factor >= 0 && factor <= math.MaxFloat32) {
				return fmt.Errorf("invalid NVFP4 scale for expert %d", i)
			}
			binary.LittleEndian.PutUint32(cell, math.Float32bits(factor))
		}
	}
	return nil
}
func (w *Weight) expertRow(dst []float32, row int) {
	offset, n := row*w.Cols, w.Rows*w.Cols
	if w.DType == ExpertNVFP4Type || w.DType == RoutedNVFP4Type {
		meta := w.Data[n/2+n/16:]
		expert := offset / int(binary.LittleEndian.Uint32(meta))
		factor := math.Float32frombits(binary.LittleEndian.Uint32(meta[(1+expert)*4:]))
		for i := 0; i < w.Cols; i += 16 {
			index := offset + i
			scale := factor * e4m3(w.Data[n/2+index/16])
			for j, v := range w.Data[index/2:][:8] {
				dst[i+2*j] = e2m1[v&15] * scale
				dst[i+2*j+1] = e2m1[v>>4] * scale
			}
		}
		return
	}
	for i := 0; i < w.Cols; i += 32 {
		index := offset + i
		exp := w.Data[n+index/32]
		scale := math.Float32frombits(uint32(exp) << 23)
		if exp == 0 {
			scale = 0x1p-127
		}
		for j, b := range w.Data[index:][:32] {
			v := e4m3(b&127) * scale
			if b&128 != 0 {
				v = -v
			}
			dst[i+j] = v
		}
	}
}
