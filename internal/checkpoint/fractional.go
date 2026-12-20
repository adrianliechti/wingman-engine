package checkpoint

import (
	"encoding/binary"
	"fmt"
	"os"
	"slices"
)

// Muse stores low-nibble-first codes and two FP16 values for every 256
// columns. The offset is added to the code *before* scaling.
const FractionalType = "fractional_q4"
const fractionalGroup = 256

type Fractional struct {
	codes, scales, offsets Tensor
}

func (s *Snapshot) Fractional(name string, rows, cols int) (*Fractional, error) {
	if rows < 1 || cols < 1 || cols%fractionalGroup != 0 || rows > (1<<32-1)/cols {
		return nil, fmt.Errorf("%s: invalid fractional Q4 dimensions %d x %d", name, rows, cols)
	}
	var err error
	tensor := func(suffix, dtype string, width int) Tensor {
		key := name + ".weight_" + suffix
		t := s.Tensors[key]
		if err == nil && (t.DType != dtype || !slices.Equal(t.Shape, []int{rows, width})) {
			err = fmt.Errorf("%s: expected %s [%d %d], got %s %v", key, dtype, rows, width, t.DType, t.Shape)
		}
		return t
	}
	f := &Fractional{tensor("packed", "U8", cols/2), tensor("scale", "F16", cols/fractionalGroup), tensor("offset", "F16", cols/fractionalGroup)}
	return f, err
}

func (f *Fractional) Size() int { return int(f.codes.Size + f.scales.Size + f.offsets.Size) }

// LoadInto can read straight into a shared Metal buffer. Keep the codes as
// shipped and interleave scale and offset so each warp needs one metadata word.
func (f *Fractional) LoadInto(dst []byte) error {
	if len(dst) != f.Size() {
		return fmt.Errorf("invalid fractional Q4 buffer size %d", len(dst))
	}
	read := func(t Tensor, buf []byte) error {
		file, err := os.Open(t.File)
		if err != nil {
			return err
		}
		defer file.Close()
		_, err = file.ReadAt(buf, t.Offset)
		return err
	}
	if err := read(f.codes, dst[:f.codes.Size]); err != nil {
		return err
	}
	dst = dst[f.codes.Size:]
	meta := make([]byte, len(dst))
	scales, offsets := meta[:f.scales.Size], meta[f.scales.Size:]
	if err := read(f.scales, scales); err != nil {
		return err
	}
	if err := read(f.offsets, offsets); err != nil {
		return err
	}
	for i := 0; i < len(scales); i += 2 {
		copy(dst[2*i:2*i+2], scales[i:i+2])
		copy(dst[2*i+2:2*i+4], offsets[i:i+2])
	}
	return nil
}

func (f *Fractional) Load() (*Weight, error) {
	w := &Weight{Rows: f.codes.Shape[0], Cols: 2 * f.codes.Shape[1], DType: FractionalType, Data: make([]byte, f.Size())}
	return w, f.LoadInto(w.Data)
}

func (w *Weight) fractionalRow(dst []float32, row int) {
	start := row * w.Cols
	for i := 0; i < w.Cols; i += fractionalGroup {
		index := start + i
		meta := w.Data[w.Rows*w.Cols/2+4*(index/fractionalGroup):]
		scale, offset := half(binary.LittleEndian.Uint16(meta)), half(binary.LittleEndian.Uint16(meta[2:]))
		out := dst[i : i+fractionalGroup]
		for j, v := range w.Data[index/2:][:fractionalGroup/2] {
			out[2*j] = (float32(v&15) + offset) * scale
			out[2*j+1] = (float32(v>>4) + offset) * scale
		}
	}
}

func (f *Fractional) Format() string { return FractionalType }
