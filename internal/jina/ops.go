package jina

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// Device uses the same projection cache as the image pipeline. The extra
// operations cover low-rank adapters and sliding attention.
type Device interface {
	vision.Device
	SetContext(context.Context)
	LoRA(dst, x []float32, w param, a Adapter, in, out int) error
	Causal(q, k, v []float32, heads, kvHeads, d, window int, scale float32) error
}

type run struct {
	*Model
	ctx                context.Context
	err                error
	task               *task
	raw                []byte
	weight, low, delta []float32
}

func (m *Model) start(ctx context.Context) *run {
	if m.Device != nil {
		m.Device.SetContext(ctx)
	}
	return &run{Model: m, ctx: ctx}
}

func scratch[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	return s[:n]
}

// Keep small parameters and frequently reused projections. Stream the rest.
func (r *run) read(p param) []float32 {
	if r.err != nil || p.Count == 0 {
		return nil
	}
	if r.err = r.ctx.Err(); r.err != nil {
		return nil
	}
	id := key(p)
	if x := r.cache[id]; x != nil {
		return x
	}
	r.raw = scratch(r.raw, p.Bytes())
	if p.Count <= 8192 || r.cacheBytes+4*p.Count <= 2<<30 {
		x := make([]float32, p.Count)
		if r.err = p.Read(x, r.raw); r.err != nil {
			return nil
		}
		if r.cache == nil {
			r.cache = make(map[weightKey][]float32)
		}
		r.cache[id] = x
		r.cacheBytes += 4 * p.Count
		return x
	}
	r.weight = scratch(r.weight, p.Count)
	if r.err = p.Read(r.weight, r.raw); r.err != nil {
		return nil
	}
	return r.weight
}

func (r *run) multiply(dst, x []float32, w param, in, out int) {
	if weights := r.read(w); r.err == nil {
		dense.Multiply(dst, x, weights, len(x)/in, out, in)
	}
}

// Project also implements vision.Device so that the task adapter is applied
// to the image encoder's attention and MLP in addition to the text layers.
func (r *run) Project(dst, x []float32, w param, in, out int) error {
	if r.err != nil {
		return r.err
	}
	if r.err = r.ctx.Err(); r.err != nil {
		return r.err
	}
	var a Adapter
	if r.task != nil {
		a = r.task.adapters[key(w)]
	}
	if r.Device != nil {
		if a.Rank == 0 {
			r.err = r.Device.Project(dst, x, w, in, out)
		} else {
			r.err = r.Device.LoRA(dst, x, w, a, in, out)
		}
		return r.err
	}
	r.multiply(dst, x, w, in, out)
	if a.Rank > 0 && r.err == nil {
		r.low = scratch(r.low, len(x)/in*a.Rank)
		r.delta = scratch(r.delta, len(dst))
		r.multiply(r.low, x, a.A, in, a.Rank)
		r.multiply(r.delta, r.low, a.B, a.Rank, out)
		add(dst, r.delta)
	}
	return r.err
}

func (r *run) linear(x []float32, w param, in int) []float32 {
	if r.err != nil {
		return nil
	}
	out := w.Count / in
	dst := make([]float32, len(x)/in*out)
	r.Project(dst, x, w, in, out)
	return dst
}

func add(x, y []float32) {
	for i, v := range y {
		x[i] += v
	}
}

func bias(x, b []float32) {
	if len(b) == 0 {
		return
	}
	for i := 0; i < len(x); i += len(b) {
		add(x[i:], b)
	}
}

func (r *run) GELU(dst, x, b []float32, up, down param, h, m int, approx bool) error {
	z := r.linear(x, up, h)
	if r.err != nil {
		return r.err
	}
	bias(z, b)
	dense.GELU(z, approx)
	return r.Project(dst, z, down, m, h)
}

func (r *run) Gated(dst, x []float32, gate, up, down param, h, m int, gelu bool) error {
	if r.err != nil {
		return r.err
	}
	if r.Device != nil && r.task == nil {
		r.err = r.Device.Gated(dst, x, gate, up, down, h, m, gelu)
		return r.err
	}
	a, b := r.linear(x, gate, h), r.linear(x, up, h)
	if r.err != nil {
		return r.err
	}
	if gelu {
		dense.GELU(a, true)
		for i := range a {
			a[i] *= b[i]
		}
	} else {
		dense.Parallel(len(a)/m, m, func(i int) {
			for j := i * m; j < (i+1)*m; j++ {
				a[j] = a[j] * b[j] / float32(1+math.Exp(-float64(a[j])))
			}
		})
	}
	return r.Project(dst, a, down, m, h)
}

// The encoder borrows the device for the duration of this request.
func (r *run) Close() {}

func (r *run) Attention(q, k, v, pk, pv []float32, heads, kvHeads, d int, causal bool) error {
	if r.err != nil {
		return r.err
	}
	if r.Device != nil {
		r.err = r.Device.Attention(q, k, v, pk, pv, heads, kvHeads, d, causal)
		return r.err
	}
	if len(pk) > 0 {
		k, v = slices.Concat(pk, k), slices.Concat(pv, v)
	}
	dense.GroupedAttention(r.ctx, q, k, v, heads, kvHeads, d, 0, float32(1/math.Sqrt(float64(d))), causal)
	r.err = r.ctx.Err()
	return r.err
}

func (r *run) rms(dst, x []float32, p param) {
	if g := r.read(p); r.err == nil {
		dense.Normalize(dst, x, g, nil, p.Count, r.cfg.Text.Epsilon)
	}
}
