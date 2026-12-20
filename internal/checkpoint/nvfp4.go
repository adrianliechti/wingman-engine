package checkpoint

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
)

const NVFP4Type = "nvfp4"

// NVFP4 stores low-nibble-first E2M1 pairs, an unsigned E4M3 block
// scale for each group of 16, and one FP32 scale for the entire matrix.
// Some projections also carry a calibrated scale for their input.
type NVFP4 struct {
	codes, blocks, global, input Tensor
}

func (s *Snapshot) NVFP4(name string, rows, cols int) (*NVFP4, error) {
	if rows < 1 || cols < 1 || cols%64 != 0 || rows > (1<<32-1)/cols {
		return nil, fmt.Errorf("%s: invalid NVFP4 dimensions", name)
	}
	f := &NVFP4{s.Tensors[name+".weight"], s.Tensors[name+".weight_scale"], s.Tensors[name+".weight_scale_2"], s.Tensors[name+".input_scale"]}
	scalar := func(t Tensor) bool { return t.DType == "F32" && (len(t.Shape) == 0 || slices.Equal(t.Shape, []int{1})) }
	if f.codes.DType != "U8" || !slices.Equal(f.codes.Shape, []int{rows, cols / 2}) ||
		f.blocks.DType != "F8_E4M3" || !slices.Equal(f.blocks.Shape, []int{rows, cols / 16}) ||
		!scalar(f.global) || (f.input.DType != "" && !scalar(f.input)) {
		return nil, fmt.Errorf("%s: expected NVFP4 [%d %d] with E4M3 and FP32 scales", name, rows, cols)
	}
	return f, nil
}

func (f *NVFP4) Format() string { return NVFP4Type }
func (f *NVFP4) Size() int      { return int(f.codes.Size+f.blocks.Size) + 8 }

func (f *NVFP4) LoadInto(dst []byte) error {
	if len(dst) != f.Size() {
		return fmt.Errorf("invalid NVFP4 buffer size")
	}
	for _, t := range []Tensor{f.codes, f.blocks, f.global, f.input} {
		if t.DType == "" {
			clear(dst)
			break
		}
		file, err := os.Open(t.File)
		if err != nil {
			return err
		}
		_, err = file.ReadAt(dst[:t.Size], t.Offset)
		file.Close()
		if err != nil {
			return err
		}
		if t.DType == "F32" {
			v := math.Float32frombits(binary.LittleEndian.Uint32(dst))
			if !(v > 0 && v <= math.MaxFloat32) {
				return fmt.Errorf("invalid NVFP4 tensor scale %g", v)
			}
		}
		dst = dst[t.Size:]
	}
	return nil
}

func (f *NVFP4) Load() (*Weight, error) {
	w := &Weight{Rows: f.codes.Shape[0], Cols: f.codes.Shape[1] * 2, DType: NVFP4Type, Data: make([]byte, f.Size())}
	return w, f.LoadInto(w.Data)
}

func e4m3(v byte) float32 {
	if v < 8 {
		return float32(v) / 512
	}
	return math.Float32frombits(uint32(v)<<20 + 120<<23)
}

func (w *Weight) nvRow(dst []float32, row int) {
	scale := math.Float32frombits(binary.LittleEndian.Uint32(w.Data[len(w.Data)-8:]))
	for i := 0; i < w.Cols; i += 16 {
		index := row*w.Cols + i
		s := scale * e4m3(w.Data[w.Rows*w.Cols/2+index/16])
		for j, v := range w.Data[index/2:][:8] {
			dst[i+2*j] = e2m1[v&15] * s
			dst[i+2*j+1] = e2m1[v>>4] * s
		}
	}
}

func (f *NVFP4) Calibrated() bool { return f.input.DType != "" }
