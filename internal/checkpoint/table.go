package checkpoint

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
)

// Store one complete affine weight per row, so a lookup reads its codes
// and BF16 scale/offset pairs in one contiguous range.
func TableRowBytes4(cols int) int {
	if cols < 32 || cols%32 != 0 {
		return 0
	}
	return cols / 32 * 20
}

func (t Tensor) writeTable4(ctx context.Context, dst io.Writer, buf []byte) error {
	cols := t.Shape[1]
	row := TableRowBytes4(cols)
	if row == 0 || cols > len(buf)/2 {
		return errors.New("invalid INT4 table row")
	}
	f, err := os.Open(t.File)
	if err != nil {
		return err
	}
	defer f.Close()
	src := io.NewSectionReader(f, t.Offset, t.Size)
	chunk := len(buf) / (2 * cols)
	out := make([]byte, min(chunk, t.Shape[0])*row)
	for at := 0; at < t.Shape[0]; at += chunk {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := min(chunk, t.Shape[0]-at)
		if _, err := io.ReadFull(src, buf[:2*cols*n]); err != nil {
			return err
		}
		err := parallelRanges(n, min(6, 1+n/1024), func(start, end int) error {
			w := Weight{Rows: 1, Cols: cols, Bits: 4}
			var x [32]float32
			for i := start; i < end; i++ {
				w.Data = out[i*row:][:row]
				for j := 0; j < cols; j += len(x) {
					decode(x[:], buf[2*(i*cols+j):], "BF16")
					if err := w.pack(j/len(x), x[:]); err != nil {
						return err
					}
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
		if _, err := dst.Write(out[:n*row]); err != nil {
			return err
		}
	}
	return nil
}

// E4M3FN has a signed zero, subnormals in units of 2^-9, and a maximum
// finite magnitude of 448. The two NaN encodings are invalid table values.
func E4M3(v byte) float32 {
	if v&127 == 127 {
		return float32(math.NaN())
	}
	x := e4m3(v & 127)
	if v&128 != 0 {
		return -x
	}
	return x
}

func toE4M3(x float32) byte {
	sign := byte(math.Float32bits(x)>>24) & 128
	a := math.Abs(float64(x))
	if a >= 448 {
		return sign | 126
	}
	if a < 1.0/64 {
		return sign | byte(math.RoundToEven(a*512))
	}
	m, e := math.Frexp(a)
	// Rounding the mantissa up to 16 carries into the next exponent.
	return sign | byte((e+5)*8+int(math.RoundToEven(m*16)))
}

type tableEncoder struct {
	scale float32
	codes [1 << 16]byte
}

type tableMax uint16

func (m *tableMax) Write(p []byte) (int, error) {
	if len(p)%2 != 0 {
		return 0, io.ErrUnexpectedEOF
	}
	peak := *m
	for i := 0; i < len(p); i += 2 {
		peak = max(peak, tableMax(binary.LittleEndian.Uint16(p[i:])&0x7fff))
	}
	*m = peak
	return len(p), nil
}

// Determine one scale for this checkpoint. BF16 magnitude codes are
// monotonic, so the first pass does not need floating-point conversions.
func (x *Export) tableEncoder(ctx context.Context, buf []byte) (*tableEncoder, error) {
	var peak tableMax
	for _, e := range x.manifest.Tensors {
		if x.isTable(e.Name) {
			if err := x.source.Tensors[e.Name].copyTo(ctx, &peak, buf); err != nil {
				return nil, err
			}
		}
	}
	if peak >= 0x7f80 {
		return nil, errors.New("non-finite n-gram embedding")
	}
	t := &tableEncoder{scale: math.Float32frombits(uint32(peak)<<16) / 448}
	if peak == 0 {
		t.scale = 1
	}
	if t.scale == 0 {
		t.scale = math.SmallestNonzeroFloat32
	}
	for i := range t.codes {
		t.codes[i] = toE4M3(math.Float32frombits(uint32(i)<<16) / t.scale)
	}
	return t, nil
}

type tableWriter struct {
	*tableEncoder
	dst io.Writer
}

func (t *tableEncoder) writer(w io.Writer) io.Writer { return tableWriter{t, w} }

func (t tableWriter) Write(p []byte) (int, error) {
	// The conversion input belongs to copyTo. Use a separate output
	// buffer so Write never modifies its caller's slice.
	if len(p)%2 != 0 {
		return 0, io.ErrUnexpectedEOF
	}
	var buf [32 << 10]byte
	for i := 0; i < len(p); {
		n := min(len(buf), (len(p)-i)/2)
		for j := range n {
			buf[j] = t.codes[binary.LittleEndian.Uint16(p[i+2*j:])]
		}
		if _, err := t.dst.Write(buf[:n]); err != nil {
			return i, err
		}
		i += 2 * n
	}
	return len(p), nil
}
