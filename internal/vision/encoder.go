package vision

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

type workspace struct {
	*Encoder
	device Device
	ctx    context.Context
	err    error
	raw    []byte
	weight []float32
}

func (w *workspace) read(p param) []float32 {
	v := w.weight[:p.Count]
	if w.err == nil {
		w.err = w.ctx.Err()
	}
	if w.err == nil && p.Count > 0 {
		w.err = p.Read(v, w.raw)
	}
	return v
}

func (w *workspace) apply(l linear, x []float32) []float32 {
	rows := len(x) / l.in
	out := make([]float32, rows*l.out)
	if w.err != nil {
		return out
	}
	if w.device != nil {
		w.err = w.device.Project(out, x, l.weight, l.in, l.out)
	} else if weights := w.read(l.weight); w.err == nil {
		dense.Multiply(out, x, weights, rows, l.out, l.in)
	}
	w.addBias(out, l.bias)
	return out
}

func (w *workspace) addBias(out []float32, p param) {
	if w.err != nil || p.Count == 0 {
		return
	}
	bias := w.read(p)
	for i := 0; i < len(out); i += len(bias) {
		for j, b := range bias {
			out[i+j] += b
		}
	}
}

func (w *workspace) normalize(n norm, x []float32) []float32 {
	if n.gain.Count == 0 {
		return x
	}
	h := w.hidden
	gain := slices.Clone(w.read(n.gain))
	bias := w.read(n.bias)
	out := make([]float32, len(x))
	dense.Parallel(len(x)/h, h, func(i int) {
		r := x[i*h:][:h]
		var mean, ss float32
		if len(bias) > 0 {
			for _, v := range r {
				mean += v
			}
			mean /= float32(h)
		}
		for _, v := range r {
			ss += (v - mean) * (v - mean)
		}
		scale := float32(1 / math.Sqrt(float64(ss/float32(h)+w.epsilon)))
		dst := out[i*h:][:h]
		for j, v := range r {
			dst[j] = (v - mean) * scale * gain[j]
			if len(bias) > 0 {
				dst[j] += bias[j]
			}
		}
	})
	return out
}

func (w *workspace) residual(x, y []float32, p param) {
	scale := w.read(p)
	for i, v := range y {
		if len(scale) > 0 {
			v *= scale[i%len(scale)]
		}
		x[i] += v
	}
}

func gelu(x []float32, approx bool) {
	dense.Parallel((len(x)+1023)/1024, 1024, func(i int) {
		for j := i * 1024; j < min((i+1)*1024, len(x)); j++ {
			v := float64(x[j])
			if approx {
				x[j] = float32(0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v))))
			} else {
				x[j] = float32(0.5 * v * (1 + math.Erf(v/math.Sqrt2)))
			}
		}
	})
}

func (w *workspace) mlp(b block, x []float32) []float32 {
	if w.device != nil && w.err == nil {
		out := make([]float32, len(x))
		if b.gate.in != 0 {
			w.err = w.device.SwiGLU(out, x, b.gate.weight, b.up.weight, b.down.weight, b.up.in, b.up.out)
		} else if bias := w.read(b.up.bias); w.err == nil {
			w.err = w.device.GELU(out, x, bias, b.up.weight, b.down.weight, b.up.in, b.up.out, w.kind == Qwen)
		}
		w.addBias(out, b.down.bias)
		return out
	}
	y := w.apply(b.up, x)
	if b.gate.in != 0 {
		gate := w.apply(b.gate, x)
		for i, g := range gate {
			y[i] *= g / float32(1+math.Exp(-float64(g)))
		}
	} else {
		gelu(y, w.kind == Qwen)
	}
	return w.apply(b.down, y)
}

// Position tables use corner alignment for Qwen and pixel centres for
// Muse and Inkling. Muse samples a transposed target grid with zero padding.
func (e *Encoder) addPosition(dst, table []float32, x, y, width, height int) {
	if len(table) == 0 {
		return
	}
	if e.kind == Muse {
		i := y*width + x
		x, y, width, height = i%height, i/height, height, width
	}
	coord := func(i, n int) float64 {
		if e.kind == Qwen {
			return float64(i*(e.grid-1)) / float64(n-1)
		}
		return (float64(i)+0.5)*float64(e.grid)/float64(n) - 0.5
	}
	u, v := coord(x, width), coord(y, height)
	x0, y0 := int(math.Floor(u)), int(math.Floor(v))
	for j := y0; j <= y0+1; j++ {
		for i := x0; i <= x0+1; i++ {
			if e.kind == Muse && (j < 0 || j >= e.grid || i < 0 || i >= e.grid) {
				continue
			}
			a := float32((1 - math.Abs(u-float64(i))) * (1 - math.Abs(v-float64(j))))
			index := min(e.grid-1, max(0, j))*e.grid + min(e.grid-1, max(0, i))
			for k, b := range table[index*e.hidden:][:e.hidden] {
				dst[k] += a * b
			}
		}
	}
}

type rotation struct{ cos, sin float32 }

func (e *Encoder) rotary(dst []rotation, x, y int) {
	if e.kind == Inkling || e.kind == Muse {
		y, x = x+1, y+1
	}
	quarter := len(dst) / 2
	for j := range dst {
		pos := y
		if j >= quarter {
			pos = x
		}
		freq := float64(j % quarter)
		if e.kind == Mistral && j >= quarter {
			freq += 0.5
		}
		s, c := math.Sincos(float64(pos) * math.Pow(10000, -freq/float64(quarter)))
		dst[j] = rotation{float32(c), float32(s)}
	}
}

func (e *Encoder) rotatePair(qr, kr []float32, rot []rotation) {
	d := len(qr)
	for j, r := range rot {
		a, b := j, j+d/2
		if e.kind == Mistral || e.kind == Inkling {
			a, b = j*2, j*2+1
		}
		qr[a], qr[b] = qr[a]*r.cos-qr[b]*r.sin, qr[a]*r.sin+qr[b]*r.cos
		kr[a], kr[b] = kr[a]*r.cos-kr[b]*r.sin, kr[a]*r.sin+kr[b]*r.cos
	}
}

// Pack one window in row-major order, preserving the checkpoint's original
// patch positions for RoPE even when the rows are not consecutive.
func (w *workspace) attendDevice(out, q, k, v []float32, stride int, rot []rotation, region []int) {
	h, d := w.hidden, w.hidden/w.heads
	count := len(region) * h
	queries, keys, values := make([]float32, count), make([]float32, count), make([]float32, count)
	dense.Parallel(len(region), h, func(i int) {
		row := region[i]
		off := row * stride
		copy(queries[i*h:][:h], q[off:])
		copy(keys[i*h:][:h], k[off:])
		copy(values[i*h:][:h], v[off:])
		angles := rot[row*(d/2):][:d/2]
		for j := i * h; j < (i+1)*h; j += d {
			w.rotatePair(queries[j:][:d], keys[j:][:d], angles)
		}
	})
	w.err = w.device.Attention(queries, keys, values, nil, nil, w.heads, w.heads, d, false)
	if w.err != nil {
		return
	}
	for i, row := range region {
		copy(out[row*h:][:h], queries[i*h:])
	}
}

// Gather each attention region by head. Tiling query rows bounds score
// storage even for a full-resolution frame. Regions never cross frames.
func (w *workspace) attend(q, k, v []float32, rot []rotation, regions [][]int) []float32 {
	h, d := w.hidden, w.hidden/w.heads
	out := make([]float32, len(rot)*2*w.heads)
	stride := h
	if k == nil {
		stride = 3 * h
		k, v = q[h:], q[2*h:]
	}
	for _, region := range regions {
		n := len(region)
		if w.device != nil && d <= 128 {
			w.attendDevice(out, q, k, v, stride, rot, region)
			if w.err != nil {
				return out
			}
			continue
		}
		dense.Parallel(w.heads, n*n*d, func(head int) {
			if w.ctx.Err() != nil {
				return
			}
			queries, keys, values := make([]float32, n*d), make([]float32, n*d), make([]float32, n*d)
			for i, row := range region {
				off := row*stride + head*d
				qr, kr := queries[i*d:][:d], keys[i*d:][:d]
				copy(qr, q[off:][:d])
				copy(kr, k[off:][:d])
				for j := range d {
					values[j*n+i] = v[off+j]
				}
				w.rotatePair(qr, kr, rot[row*(d/2):][:d/2])
			}
			dense.Attention(w.ctx, queries, keys, values, d, false)
			for i, row := range region {
				copy(out[row*h+head*d:][:d], queries[i*d:][:d])
			}
		})
	}
	return out
}

// Encode batches independent images and temporal pairs to amortize weight
// reads without retaining the tower or expanding a whole video at once.
func (e *Encoder) Encode(ctx context.Context, frames []Frame) ([][]float32, error) {
	return e.EncodeWithDevice(ctx, frames, nil)
}

func (e *Encoder) EncodeWithDevice(ctx context.Context, frames []Frame, device Device) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(frames) == 0 {
		return nil, nil
	}
	w := workspace{Encoder: e, device: device, ctx: ctx, raw: make([]byte, e.maxBytes), weight: make([]float32, e.maxWeight)}
	var out [][]float32
	for len(frames) > 0 {
		total, n := 0, 0
		for _, f := range frames {
			size := f.Width * f.Height
			if n > 0 && total+size > 512 {
				break
			}
			total += size
			n++
		}
		x := w.batch(frames[:n], total)
		if w.err != nil {
			return nil, w.err
		}
		for _, f := range frames[:n] {
			size := f.Width * f.Height * e.output
			out = append(out, x[:size:size])
			x = x[size:]
		}
		frames = frames[n:]
	}
	return out, ctx.Err()
}

func (w *workspace) batch(frames []Frame, count int) []float32 {
	h, d := w.hidden, w.hidden/w.heads
	cls := 0
	if w.kind == Inkling {
		cls = 1
	}
	rows := count*4 + cls*len(frames)
	patches := make([]float32, 0, count*4*w.patches.in)
	for _, f := range frames {
		if w.err = w.ctx.Err(); w.err != nil {
			return nil
		}
		patches = append(patches, w.patchify(f)...)
	}
	embedded := w.apply(w.patches, patches)
	x := make([]float32, rows*h)
	rot := make([]rotation, rows*d/2)
	class := slices.Clone(w.read(w.class))
	for i, v := range w.read(w.classPos) {
		class[i] += v
	}
	table := w.read(w.positions)
	var full, windows [][]int
	var merge []int
	offset := 0
	for _, f := range frames {
		width, height := 2*f.Width, 2*f.Height
		n := width*height + cls
		region := make([]int, n)
		if cls > 0 {
			copy(x[offset*h:], class)
			w.rotary(rot[offset*d/2:][:d/2], -1, -1)
			offset++
		}
		var tiles [][]int
		if w.kind == Muse {
			tiles = make([][]int, ((width+w.grid-1)/w.grid)*((height+w.grid-1)/w.grid))
		}
		for i := range width * height {
			row := offset + i
			region[i+cls] = row
			r := x[row*h:][:h]
			copy(r, embedded[:h])
			embedded = embedded[h:]
			u, v := i%width, i/width
			w.addPosition(r, table, u, v, width, height)
			w.rotary(rot[row*d/2:][:d/2], u, v)
			if tiles != nil {
				id := v/w.grid*((width+w.grid-1)/w.grid) + u/w.grid
				tiles[id] = append(tiles[id], row)
			}
			if u%2 == 0 && v%2 == 0 {
				merge = append(merge, row, row+1, row+width, row+width+1)
			}
		}
		region[0] = offset - cls
		full = append(full, region)
		windows = append(windows, tiles...)
		offset += width * height
	}
	x = w.normalize(w.pre, x)
	for _, b := range w.layers {
		if w.err != nil {
			return nil
		}
		in := w.normalize(b.n1, x)
		q := w.apply(b.q, in)
		var k, v []float32
		if b.k.in != 0 {
			k, v = w.apply(b.k, in), w.apply(b.v, in)
		}
		if w.err != nil {
			return nil
		}
		regions := full
		if b.window {
			regions = windows
		}
		a := w.attend(q, k, v, rot, regions)
		w.residual(x, w.apply(b.o, a), b.scale1)
		in = w.normalize(b.n2, x)
		y := w.mlp(b, in)
		if w.err != nil {
			return nil
		}
		w.residual(x, y, b.scale2)
	}
	x = w.normalize(w.post, x)
	merged := make([]float32, len(merge)*h)
	for i, row := range merge {
		r := x[row*h:][:h]
		if w.kind == Muse || w.kind == Mistral {
			for j, v := range r {
				merged[(i/4*h+j)*4+i%4] = v
			}
		} else {
			copy(merged[i*h:], r)
		}
	}
	for i, l := range w.project {
		merged = w.apply(l, merged)
		if i+1 < len(w.project) && !(w.kind == Mistral && i == 0) {
			gelu(merged, w.kind == Mistral)
		}
	}
	return merged
}
