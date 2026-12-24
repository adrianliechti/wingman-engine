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
	files := make(nvFiles)
	defer files.close()
	return f.read(files, dst, dst[f.codes.Size:], dst[len(dst)-8:], dst[len(dst)-4:])
}

// A routed layer can span thousands of tensor slices in a few shards.
// Keep at most one descriptor per shard until the layer has loaded.
type nvFiles map[string]*os.File

func (files nvFiles) close() {
	for _, file := range files {
		file.Close()
	}
}

func (f *NVFP4) read(files nvFiles, codes, blocks, global, input []byte) error {
	for i, t := range [...]Tensor{f.codes, f.blocks, f.global, f.input} {
		if t.DType == "" {
			clear(input[:4])
			break
		}
		file := files[t.File]
		if file == nil {
			var err error
			file, err = os.Open(t.File)
			if err != nil {
				return err
			}
			files[t.File] = file
		}
		dst := [...][]byte{codes, blocks, global, input}[i][:t.Size]
		if _, err := file.ReadAt(dst, t.Offset); err != nil {
			return err
		}
		if err := checkNVFP4(t.DType, dst); err != nil {
			return err
		}
	}
	return nil
}

func checkNVFP4(dtype string, data []byte) error {
	switch dtype {
	case "F32":
		v := math.Float32frombits(binary.LittleEndian.Uint32(data))
		if !(v > 0 && v <= math.MaxFloat32) {
			return fmt.Errorf("invalid NVFP4 tensor scale %g", v)
		}
	case "F8_E4M3":
		for _, v := range data {
			if v >= 127 {
				return fmt.Errorf("invalid NVFP4 block scale 0x%02x", v)
			}
		}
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
	if len(w.Projections) != 0 {
		rows := w.Rows / len(w.Projections)
		w.Projections[row/rows].row(dst[:w.Cols], row%rows)
		return
	}
	m := NVFP4Projection{Codes: w.Data, Blocks: w.Data[w.Rows*w.Cols/2:], Global: w.Data[len(w.Data)-8:]}
	m.row(dst[:w.Cols], row)
}

func (m NVFP4Projection) row(dst []float32, row int) {
	scale := math.Float32frombits(binary.LittleEndian.Uint32(m.Global))
	for i := 0; i < len(dst); i += 16 {
		index := row*len(dst) + i
		s := scale * e4m3(m.Blocks[index/16])
		for j, v := range m.Codes[index/2:][:8] {
			dst[i+2*j] = e2m1[v&15] * s
			dst[i+2*j+1] = e2m1[v>>4] * s
		}
	}
}

func (f *NVFP4) Calibrated() bool { return f.input.DType != "" }
