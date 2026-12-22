package jina

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
)

// Device executes projections and grouped attention. The model selects the
// adapter and the attention window independently of the backend.
type Device interface {
	SetContext(context.Context)
	Project(dst, x []float32, w param, in, out int) error
	LoRA(dst, x []float32, w param, a Adapter, in, out int) error
	GroupedAttention(q, k, v []float32, heads, kvHeads, d, window int, scale float32, causal bool) error
	Close()
}

// A backend can fuse the plain feed-forward block when no adapter is active.
type gatedDevice interface {
	Gated(dst, x []float32, gate, up, down param, h, m int, gelu bool) error
}

type run struct {
	*Model
	ctx  context.Context
	err  error
	task *task
}

func (m *Model) start(ctx context.Context) (*run, error) {
	if m.Device == nil {
		return nil, invalid("encoder device is missing")
	}
	m.Device.SetContext(ctx)
	return &run{Model: m, ctx: ctx}, nil
}

func (r *run) finish() {
	r.Weights.ReleaseScratch()
	r.Device.SetContext(context.Background())
}

func (r *run) read(p param) []float32 {
	if r.err != nil || p.Count == 0 {
		return nil
	}
	if r.err = r.ctx.Err(); r.err != nil {
		return nil
	}
	var data []float32
	data, r.err = r.Weights.Read(p)
	return data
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
	if a.Rank == 0 {
		r.err = r.Device.Project(dst, x, w, in, out)
	} else {
		r.err = r.Device.LoRA(dst, x, w, a, in, out)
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
	activation.GELU(z, approx)
	return r.Project(dst, z, down, m, h)
}

func (r *run) Gated(dst, x []float32, gate, up, down param, h, m int, gelu bool) error {
	if r.err != nil {
		return r.err
	}
	if fast, ok := r.Device.(gatedDevice); ok && r.task == nil {
		r.err = fast.Gated(dst, x, gate, up, down, h, m, gelu)
		return r.err
	}
	a, b := r.linear(x, gate, h), r.linear(x, up, h)
	if r.err != nil {
		return r.err
	}
	if gelu {
		activation.GELU(a, true)
		for i := range a {
			a[i] *= b[i]
		}
	} else {
		activation.Gate(a, a, b, m)
	}
	return r.Project(dst, a, down, m, h)
}

// The encoder borrows the device for the duration of this request.
func (r *run) Close() {}

func (r *run) Attention(q, k, v, pk, pv []float32, heads, kvHeads, d int, causal bool) error {
	if r.err != nil {
		return r.err
	}
	if len(pk) > 0 {
		k, v = slices.Concat(pk, k), slices.Concat(pv, v)
	}
	r.err = r.Device.GroupedAttention(q, k, v, heads, kvHeads, d, 0, float32(1/math.Sqrt(float64(d))), causal)
	return r.err
}

func (r *run) rms(dst, x []float32, p param) {
	if g := r.read(p); r.err == nil {
		normalization.Rows(dst, x, g, nil, p.Count, r.cfg.Text.Epsilon)
	}
}
