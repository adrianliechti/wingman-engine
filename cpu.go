package engine

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

type cpuRunner struct {
	media     mediaInput
	snapshots map[*graph.Buffer][]float32
	p         *graph.Program
	values    map[*graph.Buffer][]float32
	weights   map[*graph.Buffer]*checkpoint.Weight
	rows      [][]float32
}

func (b *cpuRunner) bindMedia(m mediaInput) (func(), error) {
	b.media = m
	return func() { b.media = mediaInput{} }, nil
}

func weightTensor(b *graph.Buffer, o Options) checkpoint.Tensor {
	t := b.Tensor
	t.Q4Group64 = b.Expert && o.ExpertGroupSize == 64
	if b.Vector {
		t.Shape = []int{b.N}
	}
	return t
}

func loadBuffer(b *graph.Buffer, o Options) (*checkpoint.Weight, []float32, error) {
	if b.Packed != nil {
		w, err := b.Packed.Load()
		return w, nil, err
	}
	t := weightTensor(b, o)
	load := t.LoadMapped
	if o.Backend == "" || o.Backend == "cpu" {
		load = t.LoadCPU
	}
	w, err := load(b.Bits(o.Bits, o.ExpertBits), o.CacheDir)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", b.Name, err)
	}
	if b.Vector {
		v := make([]float32, b.N)
		w.Row(v, 0)
		return nil, v, nil
	}
	return w, nil, nil
}
func newCPU(p *graph.Program, o Options) (runner, error) {
	if p.Lexical != nil {
		if err := p.Table.Open(); err != nil {
			return nil, err
		}
	}
	b := &cpuRunner{p: p, values: make(map[*graph.Buffer][]float32), weights: make(map[*graph.Buffer]*checkpoint.Weight)}
	width := 0
	for _, v := range p.Buffers {
		if v.Name == "" {
			b.values[v] = make([]float32, v.N)
			continue
		}
		w, data, err := loadBuffer(v, o)
		if err != nil {
			b.close()
			return nil, err
		}
		if w != nil {
			b.weights[v] = w
			width = max(width, w.Cols)
		} else {
			b.values[v] = data
		}
	}
	b.rows = make([][]float32, min(12, runtime.GOMAXPROCS(0)))
	for i := range b.rows {
		b.rows[i] = make([]float32, width)
	}
	return b, nil
}
func (b *cpuRunner) close() {
	if b.p.Table != nil {
		b.p.Table.Close()
	}
	for _, w := range b.weights {
		w.Close()
	}
	b.values = nil
	b.weights = nil
}
func (b *cpuRunner) parallel(count, width int, work func(lo, hi int, row []float32)) {
	n := len(b.rows)
	if count*width < 1<<18 {
		n = 1
	}
	var wg sync.WaitGroup
	for i := 1; i < n; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); work(count*i/n, count*(i+1)/n, b.rows[i][:width]) }()
	}
	work(0, count/n, b.rows[0][:width])
	wg.Wait()
}
func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
func silu(x float32) float32    { return x * sigmoid(x) }
func gelu(x float32) float32 {
	v := float64(x)
	return float32(.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+.044715*v*v*v))))
}
func invSqrt(x float32) float32 { return float32(1 / math.Sqrt(float64(x))) }

func (b *cpuRunner) forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	p := b.p
	if p.Config.Type == "gemma4" && len(ids) > 1 {
		return b.gemmaPrompt(ctx, ids, pos)
	}
	for i, id := range ids {
		if p.Lexical != nil {
			if err := p.Table.Fetch(b.values[p.Lexical], ids[i:i+1], pos+i); err != nil {
				return nil, err
			}
		}
		end := len(p.Steps)
		if i+1 < len(ids) {
			end = p.Output
		}
		start := 0
		if row := b.media.rows[pos+i]; row != nil {
			op := p.Steps[0]
			for j := range op.Groups {
				copy(b.values[op.Dst][j*op.Width:], row)
			}
			start = 1
			// Inkling replaces already normalized text embeddings.
			if p.Config.Type == "inkling2_loop" {
				start++
			}
		}
		for _, op := range p.Steps[start:end] {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			b.step(op, id, pos+i)
		}
	}
	return b.values[p.Steps[len(p.Steps)-1].Dst], nil
}
func (b *cpuRunner) step(op graph.Step, id, pos int) {
	if pos < op.MinPosition {
		return
	}
	values := b.values
	dst, x, y, vec := values[op.Dst], values[op.X], values[op.Y], values[op.W]
	w := b.weights[op.W]
	n, d, s, a := op.Groups, op.Width, op.Stride, op.Aux
	eps := b.p.Config.Epsilon
	if op.Epsilon != 0 {
		eps = op.Epsilon
	}
	count := pos + 1
	if op.Window > 0 {
		count = min(count, op.Window)
	}
	first := pos + 1 - count
	slot := func(t int) int {
		if op.Slots > 0 {
			return t % op.Slots
		}
		return t
	}
	switch op.Kind {
	case "ik_push", "ik_join", "ik_depth", "ik_control", "ik_conv", "ik_clip", "ik_softmax":
		b.inkling(op, pos)
	case "embed4":
		for j := range n {
			row := dst[j*d:][:d]
			if y != nil && id >= a {
				copy(row, y[(id-a)*d:])
			} else {
				w.Row(row, id)
			}
			if op.QueryScale != 0 {
				for i := range row {
					row[i] *= op.QueryScale
				}
			}
		}
	case "project":
		b.parallel(n, d, func(lo, hi int, row []float32) {
			for r := lo; r < hi; r++ {
				w.Row(row, r)
				dst[slot(pos)*s+r] = dot(row, x)
			}
		})
	case "rms", "rope4", "gated_rms", "l2":
		for h := range n {
			start := h * d
			offset, anglePos := slot(pos)*s, pos
			if op.Kind == "rope4" {
				if a == 2 {
					start *= 2
				}
				if a == 4 {
					offset = (pos / 4) * s
					anglePos = pos / 4 * 4
				}
			}
			in := x[start:][:d]
			out := dst[offset+h*d:][:d]
			sum := dot(in, in)
			scale := invSqrt(sum/float32(d) + eps)
			if op.Kind == "l2" {
				scale = invSqrt(sum + 1e-6)
			}
			for j, v := range in {
				v *= scale
				switch op.Kind {
				case "rms":
					switch a {
					case graph.RMSCentered:
						v *= 1 + y[h*d+j]
					case graph.RMSPlain:
						v *= y[h*d+j]
						if op.QueryScale != 0 {
							v *= op.QueryScale
						}
					}
				case "gated_rms":
					v *= vec[j] * sigmoid(y[h*d+j])
				case "rope4":
					if a < 5 {
						v *= 1 + y[j]
					} else {
						if a >= 7 {
							v *= y[j]
						}
						if op.QueryScale != 0 {
							v *= op.QueryScale
						}
					}
				}
				out[j] = v
			}
			if op.Kind == "rope4" {
				half := b.p.Config.Dim / 8
				if a == 5 || a >= 7 {
					half = d / 2
				} else if a == 6 {
					continue
				}
				pairs := half
				if a == 8 {
					pairs /= 4
				}
				theta := b.p.Config.Theta
				if op.Theta != 0 {
					theta = op.Theta
				}
				for j := range pairs {
					coordinate := anglePos
					if b.media.positions != nil {
						coordinate = int(b.media.positions[anglePos][j%3])
					}
					sn, cs := math.Sincos(float64(coordinate) * math.Pow(theta, -float64(j)/float64(half)))
					u, v := out[j], out[j+half]
					out[j], out[j+half] = u*float32(cs)-v*float32(sn), u*float32(sn)+v*float32(cs)
				}
			}
		}
	case "silu":
		for i := range d {
			dst[i] = silu(x[i] / float32(s))
		}
	case "mix_streams":
		for i := range d {
			var sum float32
			for j := range s {
				sum += x[j*d+i] * sigmoid(y[j*d+i])
			}
			dst[i] = sum / float32(s)
		}
	case "inject":
		for j := range n {
			g := 2 * sigmoid(y[j]/float32(s))
			for i := range d {
				dst[j*d+i] += g * x[i]
			}
		}
	case "ple":
		for j := range n {
			z := dot(x[j*d:][:d], y[j*d:]) / float32(math.Sqrt(float64(d)))
			g := float32(0.5)
			if z != 0 {
				g = sigmoid(float32(math.Copysign(math.Sqrt(max(1e-6, math.Abs(float64(z)))), float64(z))))
			}
			for i := range d {
				dst[j*d+i] = vec[i] * g
			}
		}
	case "conv":
		// The first row is output. Remaining rows form a causal ring with
		// three previous activations, dilated by s in the lexical layer.
		for i := range d {
			v := x[i] * y[i*4+3]
			for k := 1; k <= 3 && k*s <= pos; k++ {
				v += y[i*4+3-k] * dst[(1+(pos-k*s)%(3*s))*d+i]
			}
			dst[(1+pos%(3*s))*d+i] = x[i]
			dst[i] = silu(v)
		}
	case "decay":
		for i := range d {
			z := float64(x[i] + vec[i])
			dst[i] = float32(math.Exp(-math.Exp(float64(y[i])) * (max(0, z) + math.Log1p(math.Exp(-math.Abs(z))))))
		}
	case "delta":
		// State is transposed to keep each value channel's key vector contiguous.
		for r := range n {
			h := r / d
			q := x[(h/a)*d:][:d]
			k := x[s+(h/a)*d:][:d]
			state := dst[n+r*d:][:d]
			if pos == 0 {
				clear(state)
			}
			for j := range state {
				state[j] *= y[h]
			}
			delta := (x[2*s+r] - dot(state, k)) * sigmoid(vec[h])
			for j := range state {
				state[j] += delta * k[j]
			}
			dst[r] = dot(state, q) * invSqrt(float32(d))
		}
	case "pool":
		for j := range d {
			if pos%4 == 0 {
				dst[j] = 0
			}
			dst[j] += x[s+j] * 0.25
		}
	case "index_score":
		count := (pos + 1) / 4
		if count <= s {
			return
		}
		for g := range count {
			var score float32
			for j := range a {
				score += max(0, dot(x[j*d:][:d], y[g*d:]))
			}
			dst[g] = score * invSqrt(float32(d))
		}
	case "m_norm":
		var mean, variance float32
		for _, v := range x[:d] {
			mean += v
		}
		mean /= float32(d)
		for _, v := range x[:d] {
			variance += (v - mean) * (v - mean)
		}
		scale := invSqrt(variance/float32(d) + eps)
		for i, v := range x[:d] {
			dst[pos*s+i] = (v-mean)*scale*y[i] + vec[i]
		}
	case "m_index":
		if count <= s {
			return
		}
		for i := range count {
			var score float32
			for h := range a {
				score += vec[h] * max(0, dot(x[h*d:][:d], y[i*d:]))
			}
			dst[i] = score
		}
	case "m_select":
		if count <= s {
			return
		}
		sorted := slices.Clone(x[:count])
		slices.Sort(sorted)
		cutoff := sorted[count-s]
		// Keep the earliest ties and visit selected keys in causal order.
		ties := s
		for _, v := range x[:count] {
			if v > cutoff {
				ties--
			}
		}
		j := 0
		for i, v := range x[:count] {
			if v > cutoff || (v == cutoff && ties > 0) {
				dst[j] = float32(i)
				j++
				if v == cutoff {
					ties--
				}
			}
		}
	case "select_blocks":
		count := (pos + 1) / 4
		dst[count] = 1
		if count <= s {
			for i := range count {
				dst[i] = 1
			}
			return
		}
		sorted := slices.Clone(x[:count])
		slices.Sort(sorted)
		threshold := sorted[count-s]
		available := s
		for i, v := range x[:count] {
			dst[i] = 0
			if v > threshold {
				dst[i] = 1
				available--
			}
		}
		for i, v := range x[:count] {
			if available > 0 && v == threshold {
				dst[i] = 1
				available--
			}
		}
	case "pack_kv":
		packKV(dst[slot(pos)*s/32*(op.KVBits+1):], x[:s], op.KVBits)
	case "score":
		for h := range n {
			for t := first; t <= pos; t++ {
				key := t
				if op.Indirect {
					if first > 0 {
						key = int(vec[t-first])
					}
				} else if vec != nil && vec[t/4] == 0 {
					dst[h*count+t-first] = -math.MaxFloat32
					continue
				}
				base := slot(key)*s + h/a*d
				var sum float32
				for j := range d {
					sum += x[h*d+j] * kvValue(y, base+j, op.KVBits)
				}
				dst[h*count+t-first] = sum * invSqrt(float32(d))
			}
		}
	case "softmax":
		for h := range n {
			start := h * count
			in := x[start:][:count]
			peak := in[0]
			for _, v := range in {
				peak = max(peak, v)
			}
			var sum float32
			for i, v := range in {
				f := float32(math.Exp(float64(v - peak)))
				dst[start+i] = f
				sum += f
			}
			for i := range in {
				dst[start+i] /= sum
			}
		}
	case "mix":
		for i := range n {
			var sum float32
			for t := first; t <= pos; t++ {
				key := t
				if op.Indirect && first > 0 {
					key = int(vec[t-first])
				}
				sum += x[i/d*count+t-first] * kvValue(y, slot(key)*s+i/d/a*d+i%d, op.KVBits)
			}
			dst[i] = sum
		}
	case "gate4":
		for j := range n {
			gate := 2*j + 1
			if a == 1 {
				gate = j
			}
			for i := range d {
				dst[j*d+i] = x[j*d+i] * sigmoid(y[gate*d+i])
			}
		}
	case "m_read":
		clear(dst[:d])
		for j := range s {
			gain := sigmoid(y[j])
			for i := range d {
				dst[i] += gain * x[j*d+i]
			}
		}
	case "m_write":
		for j := range n {
			gain, keep := 2*sigmoid(y[j]), 1-0.1*sigmoid(-vec[j])
			for i := range d {
				dst[j*d+i] = keep*dst[j*d+i] + gain*x[i]
			}
		}
	case "m_sqrelu":
		for i := range d {
			dst[i] = squareRelu(x[i])
		}
	case "m_qkv":
		copy(dst, x[:d])
		copy(dst[d:], y[:s])
		copy(dst[d+s:], vec[:a])
	case "m_gdp":
		qdim := n / s * d
		for r := range n {
			h := r / s
			state := dst[n+r*d:][:d]
			if pos == 0 {
				clear(state)
			}
			for j := range state {
				state[j] *= y[h]
			}
			for u := range a {
				part := h*a + u
				k := x[qdim+part*d:][:d]
				target := x[qdim*(a+1)+part*s+r%s]
				delta := (target - dot(k, state)) * sigmoid(vec[part])
				for j := range state {
					state[j] += delta * k[j]
				}
			}
			dst[r] = dot(state, x[h*d:]) * invSqrt(float32(d))
		}
	case "route", "m_route":
		score := func(i int) float32 {
			if op.Kind == "m_route" {
				return sigmoid(x[i]) + y[i]
			}
			return x[i]
		}
		// Softmax over selected logits equals renormalizing a full softmax.
		for i := range s {
			best := -1
		candidates:
			for j := range d {
				for k := range i {
					if int(dst[2*k]) == j {
						continue candidates
					}
				}
				if best < 0 || score(j) > score(best) {
					best = j
				}
			}
			dst[2*i] = float32(best)
		}
		var sum float32
		for i := range s {
			v := float32(math.Exp(float64(x[int(dst[2*i])] - x[int(dst[0])])))
			if op.Kind == "m_route" {
				v = sigmoid(x[int(dst[2*i])])
			}
			dst[2*i+1] = v
			sum += v
		}
		for i := range s {
			dst[2*i+1] /= sum
			if op.Kind == "route" && y != nil {
				dst[2*i+1] *= y[int(dst[2*i])]
			}
			if op.Kind == "m_route" {
				if op.QueryScale != 0 {
					dst[2*i+1] *= op.QueryScale
				} else {
					dst[2*i+1] *= 3.16
				}
			}
		}
	case "expert_in":
		b.parallel(n, d, func(lo, hi int, row []float32) {
			for i := lo; i < hi; i++ {
				if w.DType == checkpoint.ExpertNVFP4Type || w.DType == checkpoint.MXFP8Type {
					start := 2 * (int(y[2*(i/s)])*s + i%s)
					w.Row(row, start)
					g := dot(row, x)
					w.Row(row, start+1)
					dst[i] = inklingActivation(g, dot(row, x))
					continue
				}
				if w.DType == checkpoint.MXFP4Type {
					w.Row(row, int(y[2*(i/s)])*s+i%s)
					dst[i] = squareRelu(dot(row, x))
					continue
				}
				start := int(y[2*(i/s)])*2*s + i%s
				w.Row(row, start)
				g := dot(row, x)
				w.Row(row, start+s)
				if op.GELU {
					g = gelu(g)
				} else {
					g = silu(g)
				}
				dst[i] = g * dot(row, x)
			}
		})
	case "expert_out":
		b.parallel(n, d, func(lo, hi int, row []float32) {
			clear(dst[lo:hi])
			for j := range a {
				start := int(y[2*j]) * s
				for i := lo; i < hi; i++ {
					w.Row(row, start+i)
					dst[i] += dot(row, x[j*d:]) * y[2*j+1]
				}
			}
		})
	case "geglu":
		for i := range d {
			dst[i] = gelu(x[i]) * y[i]
		}
	case "gate":
		for i := range d {
			dst[i] = silu(x[i]) * y[i]
		}
	case "shared":
		g := sigmoid(vec[0])
		for i := range d {
			dst[i] = x[i] + y[i]*g
		}
	case "add":
		scale := float32(1)
		if vec != nil {
			scale = vec[0]
		}
		for i := range d {
			j := i
			if s != 0 {
				j = i % s
			}
			dst[i] = (x[i] + y[j]) * scale
		}
	default:
		panic("unknown decoder op " + op.Kind)
	}
}

func dot(a, b []float32) float32 {
	var s float32
	for i, x := range a {
		s += x * b[i]
	}
	return s
}

func (b *cpuRunner) checkpoint(save bool) error {
	if b.p.Table != nil {
		b.p.Table.Checkpoint(save)
	}
	if b.snapshots == nil {
		b.snapshots = make(map[*graph.Buffer][]float32)
	}
	for _, op := range b.p.Steps {
		start, n := op.State()
		if n == 0 {
			continue
		}
		state := b.values[op.Dst][start : start+n]
		if save {
			b.snapshots[op.Dst] = append(b.snapshots[op.Dst][:0], state...)
		} else {
			copy(state, b.snapshots[op.Dst])
		}
	}
	return nil
}

func (b *cpuRunner) windowCheckpoint(save bool) bool {
	rings := b.p.SlidingKV()
	for _, v := range rings {
		if save {
			b.snapshots[v] = append(b.snapshots[v][:0], b.values[v]...)
		} else {
			copy(b.values[v], b.snapshots[v])
		}
	}
	return len(rings) > 0
}

func squareRelu(x float32) float32 {
	v := max(float32(0), 16*float32(math.Tanh(float64(x/16))))
	return v * v
}

func packKV(dst, x []float32, bits int) {
	zero := 1<<(bits-1) - 1
	per := 32 / bits
	for len(x) > 0 {
		var peak float32
		for _, v := range x[:32] {
			peak = max(peak, v, -v)
		}
		scale := peak / float32(zero)
		dst[0] = scale
		for word := range bits {
			var q uint32
			for k := range per {
				v := zero
				if scale != 0 {
					v = int(x[word*per+k]/scale + float32(zero) + 0.5)
				}
				q |= uint32(v) << (k * bits)
			}
			dst[1+word] = math.Float32frombits(q)
		}
		dst = dst[bits+1:]
		x = x[32:]
	}
}

func kvValue(data []float32, i, bits int) float32 {
	if bits == 0 {
		return data[i]
	}
	base := i / 32 * (bits + 1)
	word := math.Float32bits(data[base+1+i%32*bits/32])
	q := int(word>>(i*bits%32)) & (1<<bits - 1)
	return float32(q-(1<<(bits-1)-1)) * data[base]
}
