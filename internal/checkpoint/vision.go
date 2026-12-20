package checkpoint

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
)

// Visual describes one vision parameter. Unlike the decoder, the encoder
// visits each matrix just once per batch. Expand into reusable scratch.
type Visual struct {
	value, scale, minimum Tensor
	nv                    *NVFP4
	Count                 int
}

func (s *Snapshot) Visual(name string, shape ...int) (Visual, error) {
	t := s.Tensors[name]
	if !t.Float() || !slices.Equal(t.Shape, shape) {
		return Visual{}, fmt.Errorf("%s: expected floating point %v, got %s %v", name, shape, t.DType, t.Shape)
	}
	return Visual{value: t, Count: int(t.Size / width(t.DType))}, nil
}

// VisionMatrix also accepts Muse's group-32 INT4 affine, INT8 symmetric,
// MXFP8 and NVFP4 projections. INT4 minima are in real units, unlike
// fractional zero points on the language side.
func (s *Snapshot) VisionMatrix(name string, rows, cols int) (Visual, error) {
	t := s.Tensors[name+".weight"]
	if t.Float() {
		return s.Visual(name+".weight", rows, cols)
	}
	v := Visual{value: t, Count: rows * cols}
	if t.DType == "U8" {
		var err error
		v.nv, err = s.NVFP4(name, rows, cols)
		return v, err
	}
	match := func(t Tensor, dtype string, n int) bool {
		return t.DType == dtype && slices.Equal(t.Shape, []int{rows, n})
	}
	if cols%32 == 0 {
		v.scale = s.Tensors[name+".weight_scale"]
		switch {
		case match(t, "F8_E4M3", cols):
			v.scale = s.Tensors[name+".weight_scale_inv"]
			if match(v.scale, "U8", cols/32) {
				return v, nil
			}
		case match(t, "I8", cols) && match(v.scale, "F16", cols/32):
			return v, nil
		case t.DType == "":
			v.value = s.Tensors[name+".weight_packed"]
			v.minimum = s.Tensors[name+".weight_min"]
			if match(v.value, "U8", cols/2) && match(v.scale, "F16", cols/32) && match(v.minimum, "F16", cols/32) {
				return v, nil
			}
		}
	}
	return Visual{}, fmt.Errorf("%s: missing or invalid vision matrix [%d %d]", name, rows, cols)
}

func (v Visual) Bytes() int {
	if v.nv != nil {
		return v.nv.Size()
	}
	return int(v.value.Size + v.scale.Size + v.minimum.Size)
}

func (v Visual) Read(dst []float32, buf []byte) error {
	dst = dst[:v.Count]
	buf = buf[:v.Bytes()]
	if v.nv != nil {
		if err := v.nv.LoadInto(buf); err != nil {
			return err
		}
		w := Weight{Rows: v.value.Shape[0], Cols: v.value.Shape[1] * 2, Data: buf}
		for r := range w.Rows {
			w.nvRow(dst[r*w.Cols:], r)
		}
		return nil
	}
	data := buf
	for _, t := range []Tensor{v.value, v.scale, v.minimum} {
		if t.Size == 0 {
			continue
		}
		f, err := os.Open(t.File)
		if err != nil {
			return err
		}
		_, err = f.ReadAt(data[:t.Size], t.Offset)
		f.Close()
		if err != nil {
			return err
		}
		data = data[t.Size:]
	}
	if v.value.Float() {
		decode(dst, buf, v.value.DType)
		return nil
	}
	if v.value.DType == "F8_E4M3" {
		w := Weight{Rows: v.value.Shape[0], Cols: v.value.Shape[1], Data: buf, DType: MXFP8Type}
		for r := range w.Rows {
			w.inklingRow(dst[r*w.Cols:], r)
		}
		return nil
	}
	scales, mins := buf[v.value.Size:], buf[v.value.Size+v.scale.Size:]
	for g := range v.Count / 32 {
		scale := half(binary.LittleEndian.Uint16(scales[g*2:]))
		out := dst[g*32:][:32]
		if v.value.DType == "I8" {
			for i, b := range buf[g*32:][:32] {
				out[i] = float32(int8(b)) * scale
			}
		} else {
			base := half(binary.LittleEndian.Uint16(mins[g*2:]))
			for i, b := range buf[g*16:][:16] {
				out[2*i] = float32(b&15)*scale + base
				out[2*i+1] = float32(b>>4)*scale + base
			}
		}
		for i, x := range out {
			out[i] = math.Float32frombits(uint32(toBF16(x)) << 16)
		}
	}
	return nil
}
