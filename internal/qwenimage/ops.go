package qwenimage

import (
	"context"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
)

// Stream parameters through one scratch buffer. Even the two BF16 towers
// together exceed the memory of many machines before expansion to float32.
type workspace struct {
	*Model
	ctx    context.Context
	err    error
	raw    []byte
	weight []float32
}

func (w *workspace) read(p checkpoint.Visual) []float32 {
	if w.err == nil {
		w.err = w.ctx.Err()
	}
	v := w.weight[:p.Count]
	if w.err == nil {
		w.err = p.Read(v, w.raw)
	}
	return v
}

func (w *workspace) project(l linear, x []float32) []float32 {
	if w.err != nil {
		return nil
	}
	rows := len(x) / l.in
	y := make([]float32, rows*l.out)
	if w.Device != nil {
		w.err = w.Device.Project(y, x, l.weight, l.in, l.out)
	} else if weights := w.read(l.weight); w.err == nil {
		dense.Multiply(y, x, weights, rows, l.out, l.in)
	}
	return y
}

func silu(x float32) float32 {
	return x / (1 + float32(math.Exp(-float64(x))))
}

func (w *workspace) mlp(b block, x []float32) []float32 {
	if w.err != nil {
		return nil
	}
	if w.Device != nil {
		out := make([]float32, len(x))
		w.err = w.Device.Gated(out, x, b.gate.weight, b.up.weight, b.down.weight, b.gate.in, b.gate.out, false)
		return out
	}
	gate := w.project(b.gate, x)
	up := w.project(b.up, x)
	if w.err != nil {
		return nil
	}
	dense.Parallel(len(gate)/b.gate.out, b.gate.out, func(i int) {
		for j := i * b.gate.out; j < (i+1)*b.gate.out; j++ {
			gate[j] = silu(gate[j]) * up[j]
		}
	})
	return w.project(b.down, gate)
}

type rotation struct{ cos, sin float32 }

// Each coordinate contributes its own group of complex frequencies. The text
// encoder uses a single sequence coordinate and the DiT uses frame, y, x.
func angles(dst []rotation, dim, pos int, theta float64) {
	for i := range dim / 2 {
		s, c := math.Sincos(float64(pos) * math.Pow(theta, -2*float64(i)/float64(dim)))
		dst[i] = rotation{float32(c), float32(s)}
	}
}

func rotate(x []float32, dim int, rot []rotation, interleaved bool) {
	half := dim / 2
	rows := len(rot) / half
	stride := len(x) / rows
	dense.Parallel(rows, stride, func(i int) {
		for off := i * stride; off < (i+1)*stride; off += dim {
			row := x[off:][:dim]
			for j, r := range rot[i*half:][:half] {
				a, b := j, j+half
				if interleaved {
					a, b = 2*j, 2*j+1
				}
				row[a], row[b] = row[a]*r.cos-row[b]*r.sin, row[b]*r.cos+row[a]*r.sin
			}
		}
	})
}

type kv struct{ k, v []float32 }

// Text queries are causal. Image queries can attend to the complete cached
// prefix and all noisy image tokens. Pack one head at a time for the CPU.
func (w *workspace) attention(b block, x []float32, rot []rotation, prefix kv, causal, dit bool) ([]float32, kv) {
	q := w.project(b.q, x)
	k := w.project(b.k, x)
	v := w.project(b.v, x)
	if w.err != nil {
		return nil, kv{}
	}
	eps := w.text.Epsilon
	if dit {
		eps = w.dit.Epsilon
	}
	d := b.qNorm.Count
	normalization.Image(q, q, w.read(b.qNorm), eps, false)
	normalization.Image(k, k, w.read(b.kNorm), eps, false)
	rotate(q, d, rot, dit)
	rotate(k, d, rot, dit)
	if w.err != nil {
		return nil, kv{}
	}
	rows, heads, kvHeads := len(q)/b.q.out, b.q.out/d, b.k.out/d
	if w.Device != nil {
		w.err = w.Device.Attention(q, k, v, prefix.k, prefix.v, heads, kvHeads, d, causal)
		return w.project(b.o, q), kv{k, v}
	}
	pre := len(prefix.k) / b.k.out
	n := rows + pre
	dense.Parallel(heads, n*rows*d, func(head int) {
		if w.ctx.Err() != nil {
			return
		}
		qh, kh, vt := make([]float32, rows*d), make([]float32, n*d), make([]float32, n*d)
		kvHead := head / (heads / kvHeads)
		for i := range n {
			keys, values, row := prefix.k, prefix.v, i
			if i >= pre {
				keys, values, row = k, v, i-pre
				copy(qh[row*d:][:d], q[(row*heads+head)*d:])
			}
			off := (row*kvHeads + kvHead) * d
			copy(kh[i*d:][:d], keys[off:])
			for j, val := range values[off:][:d] {
				vt[j*n+i] = val
			}
		}
		attention.Single(w.ctx, qh, kh, vt, d, causal)
		for i := range rows {
			copy(q[(i*heads+head)*d:][:d], qh[i*d:])
		}
	})
	return w.project(b.o, q), kv{k, v}
}
