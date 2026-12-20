package vision

import (
	"context"
	"math"
	"runtime"
	"slices"
	"sync"
)

func parallel(n, work int, fn func(int)) {
	workers := min(n, runtime.GOMAXPROCS(0), 12)
	if workers <= 1 || n*work < 1<<17 {
		for i := range n {
			fn(i)
		}
		return
	}
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := i * n / workers; j < (i+1)*n/workers; j++ {
				fn(j)
			}
		}()
	}
	wg.Wait()
}

type workspace struct {
	*Encoder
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
	weights := w.read(l.weight)
	if w.err != nil {
		return out
	}
	multiply(out, x, weights, rows, l.out, l.in)
	if l.bias.Count > 0 {
		bias := w.read(l.bias)
		for i := range rows {
			r := out[i*l.out:][:l.out]
			for j, b := range bias {
				r[j] += b
			}
		}
	}
	return out
}

func (w *workspace) normalize(n norm, x []float32) []float32 {
	if n.gain.Count == 0 {
		return x
	}
	h := w.hidden
	gain := slices.Clone(w.read(n.gain))
	bias := w.read(n.bias)
	out := make([]float32, len(x))
	parallel(len(x)/h, h, func(i int) {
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
	parallel((len(x)+1023)/1024, 1024, func(i int) {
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
	scale := float32(1 / math.Sqrt(float64(d)))
	for _, region := range regions {
		n := len(region)
		parallel(w.heads, n*n*d, func(head int) {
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
				for j, r := range rot[row*(d/2):][:d/2] {
					a, b := j, j+d/2
					if w.kind == Mistral || w.kind == Inkling {
						a, b = j*2, j*2+1
					}
					qr[a], qr[b] = qr[a]*r.cos-qr[b]*r.sin, qr[a]*r.sin+qr[b]*r.cos
					kr[a], kr[b] = kr[a]*r.cos-kr[b]*r.sin, kr[a]*r.sin+kr[b]*r.cos
				}
			}
			const tile = 64
			scores, z := make([]float32, min(tile, n)*n), make([]float32, min(tile, n)*d)
			for start := 0; start < n; start += tile {
				if w.ctx.Err() != nil {
					return
				}
				count := min(tile, n-start)
				multiply(scores, queries[start*d:], keys, count, n, d)
				for i := range count {
					row := scores[i*n:][:n]
					peak := slices.Max(row)
					var sum float32
					for j, a := range row {
						row[j] = float32(math.Exp(float64((a - peak) * scale)))
						sum += row[j]
					}
					for j := range row {
						row[j] /= sum
					}
				}
				multiply(z, scores, values, count, d, n)
				for i, row := range region[start : start+count] {
					copy(out[row*h+head*d:][:d], z[i*d:][:d])
				}
			}
		})
	}
	return out
}

// Encode batches independent images and temporal pairs to amortize weight
// reads without retaining the tower or expanding a whole video at once.
func (e *Encoder) Encode(ctx context.Context, frames []Frame) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(frames) == 0 {
		return nil, nil
	}
	w := workspace{Encoder: e, ctx: ctx, raw: make([]byte, e.maxBytes), weight: make([]float32, e.maxWeight)}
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
		y := w.apply(b.up, in)
		if w.err != nil {
			return nil
		}
		if b.gate.in != 0 {
			gate := w.apply(b.gate, in)
			for i, g := range gate {
				y[i] *= g / float32(1+math.Exp(-float64(g)))
			}
		} else {
			gelu(y, w.kind == Qwen)
		}
		w.residual(x, w.apply(b.down, y), b.scale2)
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
