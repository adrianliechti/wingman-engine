package checkpoint

import (
	"fmt"
	"math"
	"os"
	"slices"
)

const MXFP4Type = "mxfp4"

// MXFP4 stacks the routed expert matrices in expert order, followed by
// one E8M0 exponent per 32 adjacent OCP E2M1 values.
type MXFP4 struct {
	rows, cols    int
	codes, scales []Tensor
}

func (s *Snapshot) Experts(prefix, projection string, experts, rows, cols int) (*MXFP4, error) {
	if experts < 1 || rows < 1 || cols < 1 || cols%32 != 0 || experts > (1<<32-1)/rows/cols {
		return nil, fmt.Errorf("invalid expert dimensions")
	}
	m := &MXFP4{rows: rows * experts, cols: cols}
	for i := range experts {
		name := fmt.Sprintf("%s.%d.%s.weight", prefix, i, projection)
		q, e := s.Tensors[name], s.Tensors[name+"_scale"]
		if q.DType != "U8" || e.DType != "U8" || !slices.Equal(q.Shape, []int{rows, cols / 2}) || !slices.Equal(e.Shape, []int{rows, cols / 32}) {
			return nil, fmt.Errorf("%s: expected MXFP4 [%d %d] with E8M0 scales", name, rows, cols)
		}
		m.codes = append(m.codes, q)
		m.scales = append(m.scales, e)
	}
	return m, nil
}
func (m *MXFP4) Size() int      { return m.rows * m.cols / 32 * 17 }
func (m *MXFP4) Format() string { return MXFP4Type }
func (m *MXFP4) LoadInto(data []byte) error {
	if len(data) != m.Size() {
		return fmt.Errorf("invalid MXFP4 buffer size")
	}
	files := map[string]*os.File{}
	defer func() {
		for _, f := range files {
			f.Close()
		}
	}()
	// The file usually stores a matrix next to its scales. Read the
	// pair together while preserving the two planes in expert order.
	type part struct {
		file   *os.File
		offset int64
		dst    []byte
	}
	parts := make([]part, 2*len(m.codes))
	for plane, group := range [][]Tensor{m.codes, m.scales} {
		for i, t := range group {
			f := files[t.File]
			if f == nil {
				var err error
				f, err = os.Open(t.File)
				if err != nil {
					return err
				}
				files[t.File] = f
			}
			parts[2*i+plane] = part{f, t.Offset, data[:t.Size]}
			data = data[t.Size:]
		}
	}
	workers := min(8, 1+len(m.codes)/64)
	return parallelRanges(len(m.codes), workers, func(start, end int) error {
		for _, p := range parts[2*start : 2*end] {
			if _, err := p.file.ReadAt(p.dst, p.offset); err != nil {
				return err
			}
		}
		return nil
	})
}
func (m *MXFP4) Load() (*Weight, error) {
	w := &Weight{Rows: m.rows, Cols: m.cols, DType: MXFP4Type, Data: make([]byte, m.Size())}
	return w, m.LoadInto(w.Data)
}

var e2m1 = [16]float32{0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6}

func (w *Weight) mxRow(dst []float32, r int) {
	for i := 0; i < w.Cols; i += 32 {
		idx := r*w.Cols + i
		exp := w.Data[w.Rows*w.Cols/2+idx/32]
		scale := math.Float32frombits(uint32(exp) << 23)
		if exp == 0 {
			scale = 0x1p-127
		}
		for j, v := range w.Data[idx/2:][:16] {
			dst[i+2*j] = e2m1[v&15] * scale
			dst[i+2*j+1] = e2m1[v>>4] * scale
		}
	}
}
