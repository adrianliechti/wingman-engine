package checkpoint

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Visual describes a parameter streamed through reusable projection scratch.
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

// Load reads the stored bytes without decoding them.
func (v Visual) Load(buf []byte) error {
	buf = buf[:v.Bytes()]
	if v.nv != nil {
		return v.nv.LoadInto(buf)
	}
	for _, t := range []Tensor{v.value, v.scale, v.minimum} {
		if t.Size == 0 {
			continue
		}
		f, err := os.Open(t.File)
		if err != nil {
			return err
		}
		_, err = f.ReadAt(buf[:t.Size], t.Offset)
		f.Close()
		if err != nil {
			return err
		}
		if err := t.VerifyBytes(buf[:t.Size]); err != nil {
			return err
		}
		buf = buf[t.Size:]
	}
	return nil
}

func (v Visual) Read(dst []float32, buf []byte) error {
	dst = dst[:v.Count]
	buf = buf[:v.Bytes()]
	if err := v.Load(buf); err != nil {
		return err
	}
	if v.nv != nil {
		w := Weight{Rows: v.value.Shape[0], Cols: v.value.Shape[1] * 2, Data: buf}
		dense.Parallel(w.Rows, w.Cols, func(r int) {
			w.nvRow(dst[r*w.Cols:], r)
		})
		return nil
	}
	if v.value.Float() {
		// Parallelize expansion of the large BF16 transformer matrices.
		const chunk = 1 << 18
		size := int(width(v.value.DType))
		dense.Parallel((len(dst)+chunk-1)/chunk, chunk, func(i int) {
			start := i * chunk
			decode(dst[start:min(start+chunk, len(dst))], buf[start*size:], v.value.DType)
		})
		return nil
	}
	dense.Parallel(v.Count/32, 32, func(i int) {
		out := dst[i*32:][:32]
		for j, x := range v.group(buf, i) {
			out[j] = math.Float32frombits(uint32(x) << 16)
		}
	})
	return nil
}

// Rounded reports whether Read rounds a quantized matrix to BF16.
func (v Visual) Rounded() bool { return v.nv == nil && !v.value.Float() }

// ReadBF16 decodes a rounded matrix without widening its values.
func (v Visual) ReadBF16(dst, buf []byte) error {
	dst = dst[:2*v.Count]
	buf = buf[:v.Bytes()]
	if err := v.Load(buf); err != nil {
		return err
	}
	dense.Parallel(v.Count/32, 32, func(i int) {
		out := dst[i*64:][:64]
		for j, x := range v.group(buf, i) {
			binary.LittleEndian.PutUint16(out[2*j:], x)
		}
	})
	return nil
}

// Decode 32 values that share a scale. The products of MXFP8 fit BF16.
func (v Visual) group(buf []byte, i int) (out [32]uint16) {
	if v.value.DType == "F8_E4M3" {
		scale := float32(0x1p-127)
		if exp := buf[int(v.value.Size)+i]; exp > 0 {
			scale = math.Float32frombits(uint32(exp) << 23)
		}
		for j, b := range buf[i*32:][:32] {
			out[j] = toBF16(e4m3(b&127)*scale) | uint16(b&128)<<8
		}
		return out
	}
	scale := half(binary.LittleEndian.Uint16(buf[int(v.value.Size)+2*i:]))
	if v.value.DType == "I8" {
		for j, b := range buf[i*32:][:32] {
			out[j] = toBF16(float32(int8(b)) * scale)
		}
		return out
	}
	base := half(binary.LittleEndian.Uint16(buf[int(v.value.Size+v.scale.Size)+2*i:]))
	var codes [16]uint16
	for q := range codes {
		codes[q] = toBF16(float32(q)*scale + base)
	}
	for j, b := range buf[i*16:][:16] {
		out[2*j], out[2*j+1] = codes[b&15], codes[b>>4]
	}
	return out
}

// NVFP4 reports whether Load returns the layout the GPU kernels read.
func (v Visual) NVFP4() bool { return v.nv != nil }

// ReadRows reads selected embedding rows in token order without loading the vocabulary.
func (t Tensor) ReadRows(ids []int) ([]float32, error) {
	if !t.Float() || len(t.Shape) != 2 || t.Shape[1] <= 0 {
		return nil, fmt.Errorf("expected a floating point embedding matrix")
	}
	f, err := os.Open(t.File)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	cols := t.Shape[1]
	data := make([]byte, int(width(t.DType))*cols)
	out := make([]float32, len(ids)*cols)
	for i, id := range ids {
		if id < 0 || id >= t.Shape[0] {
			return nil, fmt.Errorf("embedding index %d out of range", id)
		}
		if _, err := f.ReadAt(data, t.Offset+int64(id)*int64(len(data))); err != nil {
			return nil, err
		}
		decode(out[i*cols:][:cols], data, t.DType)
	}
	return out, nil
}

// FloatTensor identifies parameters that can be sent directly to the
// native projection kernels. Packed vision formats first need Read.
func (v Visual) FloatTensor() (Tensor, bool) {
	return v.value, v.value.Float() && v.nv == nil && v.scale.Size == 0
}
