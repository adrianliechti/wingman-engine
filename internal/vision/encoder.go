package vision

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
)

type workspace struct {
	*Encoder
	device  Device
	causal  bool
	pairing int
	ctx     context.Context
	err     error
	raw     []byte
	weight  []float32
}

func (w *workspace) read(p param) []float32 {
	if w.err == nil {
		w.err = w.ctx.Err()
	}
	if w.cache != nil {
		if w.err != nil {
			return nil
		}
		var x []float32
		x, w.err = w.cache.Read(p)
		return x
	}
	v := w.weight[:p.Count]
	if w.err == nil && p.Count > 0 {
		w.err = p.Read(v, w.raw)
	}
	return v
}

func (w *workspace) apply(l Linear, x []float32) []float32 {
	rows := len(x) / l.In
	out := make([]float32, rows*l.Out)
	if w.err != nil {
		return out
	}
	if w.device != nil {
		w.err = w.device.Project(out, x, l.Weight, l.In, l.Out)
	} else if weights := w.read(l.Weight); w.err == nil {
		dense.Multiply(out, x, weights, rows, l.Out, l.In)
	}
	w.addBias(out, l.Bias)
	return out
}

func (w *workspace) addBias(out []float32, p param) {
	if w.err != nil || p.Count == 0 {
		return
	}
	bias := w.read(p)
	if w.err != nil {
		return
	}
	n := len(bias)
	dense.Parallel(len(out)/n, n, func(i int) {
		row := out[i*n:][:n]
		for j, b := range bias {
			row[j] += b
		}
	})
}

func (w *workspace) normalize(n Norm, x []float32) []float32 {
	if n.Gain.Count == 0 {
		return x
	}
	gain := slices.Clone(w.read(n.Gain))
	out := make([]float32, len(x))
	normalization.Rows(out, x, gain, w.read(n.Bias), w.hidden, w.epsilon)
	return out
}

func (w *workspace) residual(x, y []float32, p param) {
	scale := w.read(p)
	h := w.hidden
	dense.Parallel(len(y)/h, h, func(i int) {
		row := x[i*h:][:h]
		for j, v := range y[i*h:][:h] {
			if len(scale) > 0 {
				v *= scale[j]
			}
			row[j] += v
		}
	})
}

func (w *workspace) mlp(b Layer, x []float32) []float32 {
	if w.device != nil && w.err == nil {
		out := make([]float32, len(x))
		if b.Gate.In != 0 {
			w.err = w.device.Gated(out, x, b.Gate.Weight, b.Up.Weight, b.Down.Weight, b.Up.In, b.Up.Out, w.kind == Gemma)
		} else if bias := w.read(b.Up.Bias); w.err == nil {
			w.err = w.device.GELU(out, x, bias, b.Up.Weight, b.Down.Weight, b.Up.In, b.Up.Out, w.kind == Qwen)
		}
		w.addBias(out, b.Down.Bias)
		return out
	}
	y := w.apply(b.Up, x)
	if b.Gate.In != 0 {
		gate := w.apply(b.Gate, x)
		if w.kind == Gemma {
			activation.GELU(gate, true)
			for i, g := range gate {
				y[i] *= g
			}
		} else {
			for i, g := range gate {
				y[i] *= g / float32(1+math.Exp(-float64(g)))
			}
		}
	} else {
		activation.GELU(y, w.kind == Qwen)
	}
	return w.apply(b.Down, y)
}

// Position tables use corner alignment for Qwen and pixel centres for
// Muse and Inkling. Muse samples a transposed target grid with zero padding.
func (e *Encoder) addPosition(dst, table []float32, x, y, width, height int) {
	if len(table) == 0 {
		return
	}
	if e.kind == Gemma {
		for i := range dst {
			dst[i] += table[x*e.hidden+i] + table[(e.grid+y)*e.hidden+i]
		}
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

func (e *Encoder) rotary(dst []Rotation, x, y int) {
	if e.kind == Inkling || e.kind == Muse {
		y, x = x+1, y+1
	}
	theta := 10000.
	if e.kind == Gemma {
		x, y, theta = y, x, 100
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
		s, c := math.Sincos(float64(pos) * math.Pow(theta, -freq/float64(quarter)))
		dst[j] = Rotation{float32(c), float32(s)}
	}
}

// Checkpoints rotate the two halves of a head, neighboring channels, or for
// Gemma the two quarters that share an axis.
func (e *Encoder) pairing() int {
	switch e.kind {
	case Mistral, Inkling:
		return 1
	case Gemma:
		return 2
	}
	return 0
}

func (w *workspace) rotatePair(qr, kr []float32, rot []Rotation) {
	d, pairing := len(qr), w.pairing
	for j, r := range rot {
		a, b := j, j+d/2
		if pairing == 1 {
			a, b = j*2, j*2+1
		} else if pairing == 2 {
			a = j + j/(d/4)*(d/4)
			b = a + d/4
		}
		qr[a], qr[b] = qr[a]*r.Cos-qr[b]*r.Sin, qr[a]*r.Sin+qr[b]*r.Cos
		kr[a], kr[b] = kr[a]*r.Cos-kr[b]*r.Sin, kr[a]*r.Sin+kr[b]*r.Cos
	}
}

// Pack one window in row-major order, preserving the checkpoint's original
// patch positions for RoPE even when the rows are not consecutive.
func (w *workspace) attendDevice(out, q, k, v []float32, stride int, rot []Rotation, region []int) {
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
	w.err = w.device.Attention(queries, keys, values, nil, nil, w.heads, w.heads, d, w.causal)
	if w.err != nil {
		return
	}
	for i, row := range region {
		copy(out[row*h:][:h], queries[i*h:])
	}
}

// Gather each attention region by head. Tiling query rows bounds score
// storage even for a full-resolution frame. Regions never cross frames.
func (w *workspace) attend(q, k, v []float32, rot []Rotation, regions [][]int) []float32 {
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
			attention.Single(w.ctx, queries, keys, values, d, w.causal)
			for i, row := range region {
				copy(out[row*h+head*d:][:d], queries[i*d:][:d])
			}
		})
	}
	return out
}

// EmbeddingBatchTokens fits four square Clipstral stills in a single pass.
// A larger frame always runs intact so attention spans all its patches.
const EmbeddingBatchTokens = 1024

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
	w := workspace{Encoder: e, device: device, ctx: ctx, pairing: e.pairing(), raw: make([]byte, e.maxBytes), weight: make([]float32, e.maxWeight)}
	limit := 512
	if e.clipstral || e.omni {
		limit = EmbeddingBatchTokens
	}
	var out [][]float32
	for len(frames) > 0 {
		total, n := 0, 0
		for _, f := range frames {
			size := f.Width * f.Height
			if n > 0 && total+size > limit {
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
	side := w.mergeSize()
	rows := count*side*side + cls*len(frames)
	patches := make([]float32, count*side*side*w.patches.In)
	dst := patches
	for _, f := range frames {
		if w.err = w.ctx.Err(); w.err != nil {
			return nil
		}
		size := f.Width * f.Height * side * side * w.patches.In
		w.patchify(dst[:size], f)
		dst = dst[size:]
	}
	embedded := w.apply(w.patches, patches)
	if w.err != nil {
		return nil
	}
	x := make([]float32, rows*h)
	rot := make([]Rotation, rows*d/2)
	class := slices.Clone(w.read(w.class))
	for i, v := range w.read(w.classPos) {
		class[i] += v
	}
	table := w.read(w.positions)
	if w.err != nil {
		return nil
	}
	var full, windows [][]int
	var merge []int
	offset := 0
	for _, f := range frames {
		width, height := side*f.Width, side*f.Height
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
			if u%side == 0 && v%side == 0 {
				for y := range side {
					for x := range side {
						merge = append(merge, row+y*width+x)
					}
				}
			}
		}
		region[0] = offset - cls
		full = append(full, region)
		windows = append(windows, tiles...)
		offset += width * height
	}
	x = w.normalize(w.pre, x)
	if !w.resident(x, rot, full, windows) {
		w.encode(x, rot, full, windows)
	}
	if w.err != nil {
		return nil
	}
	if w.kind == Gemma {
		return w.poolGemma(x, merge)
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
			activation.GELU(merged, w.kind == Mistral)
		}
	}
	return merged
}

// Run all layers on the device when it can hold the hidden rows. Sorting the
// rows by window makes every attention region consecutive. The other
// operations work on single rows, and full attention ignores their order.
func (w *workspace) resident(x []float32, rot []Rotation, full, windows [][]int) bool {
	device, ok := w.device.(LayerDevice)
	if !ok || w.err != nil {
		return false
	}
	h, half := w.hidden, w.hidden/w.heads/2
	order := slices.Concat(windows...)
	rows, angles := x, rot
	if len(order) > 0 {
		rows, angles = make([]float32, len(x)), make([]Rotation, len(rot))
		dense.Parallel(len(order), h, func(i int) {
			copy(rows[i*h:][:h], x[order[i]*h:])
			copy(angles[i*half:][:half], rot[order[i]*half:])
		})
	}
	spans := func(regions [][]int) (out [][2]int) {
		start := 0
		for _, r := range regions {
			out = append(out, [2]int{start, start + len(r)})
			start += len(r)
		}
		return out
	}
	ok, w.err = device.EncodeLayers(rows, Tower{Kind: w.kind, Layers: w.layers, Heads: w.heads, Epsilon: w.epsilon,
		Pairing: w.pairing, Rotations: angles, Frames: spans(full), Windows: spans(windows)})
	if ok && len(order) > 0 {
		dense.Parallel(len(order), h, func(i int) { copy(x[order[i]*h:][:h], rows[i*h:]) })
	}
	return ok
}

func (w *workspace) encode(x []float32, rot []Rotation, full, windows [][]int) {
	d := w.hidden / w.heads
	for _, b := range w.layers {
		if w.err != nil {
			return
		}
		in := w.normalize(b.N1, x)
		q := w.apply(b.Q, in)
		var k, v []float32
		if b.K.In != 0 {
			k, v = w.apply(b.K, in), w.apply(b.V, in)
		}
		if w.err != nil {
			return
		}
		if w.kind == Gemma {
			normalization.Rows(q, q, w.read(b.QNorm), nil, d, w.epsilon)
			normalization.Rows(k, k, w.read(b.KNorm), nil, d, w.epsilon)
			if w.err != nil {
				return
			}
			normalization.Rows(v, v, nil, nil, d, w.epsilon)
			scale := float32(math.Sqrt(float64(d)))
			for i := range q {
				q[i] *= scale
			}
		}
		regions := full
		if b.Window {
			regions = windows
		}
		a := w.attend(q, k, v, rot, regions)
		if w.err != nil {
			return
		}
		w.residual(x, w.normalize(b.Post1, w.apply(b.O, a)), b.Scale1)
		in = w.normalize(b.N2, x)
		if w.err != nil {
			return
		}
		y := w.mlp(b, in)
		if w.err != nil {
			return
		}
		w.residual(x, w.normalize(b.Post2, y), b.Scale2)
	}
}

// Gemma averages 3x3 patches in spatial order and standardizes the pooled
// features before the unweighted RMS and language projection.
func (w *workspace) poolGemma(x []float32, merge []int) []float32 {
	h := w.hidden
	pooled := make([]float32, len(merge)/9*h)
	bias := slices.Clone(w.read(w.stdBias))
	scale := w.read(w.stdScale)
	if w.err != nil {
		return nil
	}
	root := float32(math.Sqrt(float64(h)))
	dense.Parallel(len(merge)/9, h*9, func(i int) {
		row := pooled[i*h:][:h]
		for _, patch := range merge[i*9:][:9] {
			for j, v := range x[patch*h:][:h] {
				row[j] += v / 9
			}
		}
		for j, v := range row {
			row[j] = (v*root - bias[j]) * scale[j]
		}
	})
	normalization.Rows(pooled, pooled, nil, nil, h, w.epsilon)
	return w.apply(w.project[0], pooled)
}
