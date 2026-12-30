// Package audio provides shared speech model operations and audio preprocessing.
package audio

import (
	"context"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
	"github.com/adrianliechti/wingman-engine/internal/kernels/residual"
)

// Device is the subset of the shared encoder backend used by the speech models.
type Device interface {
	SetContext(context.Context)
	Project(dst, x []float32, w checkpoint.Visual, in, out int) error
	GroupedAttention(q, k, v []float32, heads, kvHeads, d, window int, scale float32, causal bool) error
	Close()
}

type Base struct {
	Device          Device
	Weights         checkpoint.FloatCache
	SourceBytes     int64
	Tensors, Shards int
}

// Run holds the first error for a serialized inference request.
type Run struct {
	model *Base
	Ctx   context.Context
	Err   error
}

func (m *Base) Start(ctx context.Context) Run {
	m.Device.SetContext(ctx)
	return Run{model: m, Ctx: ctx}
}

func (r *Run) Finish() {
	r.model.Device.SetContext(context.Background())
	r.model.Weights.ReleaseScratch()
}

// Validate each parameter at open time, without reading tensor payloads.
type Binder struct {
	Snapshot *checkpoint.Snapshot
	Err      error
}

type param = checkpoint.Visual

func (b *Binder) Get(name string, shape ...int) param {
	if b.Err != nil {
		return param{}
	}
	var p param
	p, b.Err = b.Snapshot.Visual(name, shape...)
	return p
}

type Projection struct {
	W, B    param
	In, Out int
}

func (b *Binder) Matrix(name string, in, out int) Projection {
	return Projection{W: b.Get(name+".weight", out, in), In: in, Out: out}
}

func (b *Binder) Linear(name string, in, out int) Projection {
	p := b.Matrix(name, in, out)
	p.B = b.Get(name+".bias", out)
	return p
}

func (b *Binder) Conv(name string, in, out, size int) Projection {
	return Projection{W: b.Get(name+".weight", out, in, size), B: b.Get(name+".bias", out), In: in * size, Out: out}
}

type LayerNorm struct{ gain, bias param }

func (b *Binder) Norm(name string, width int) LayerNorm {
	return LayerNorm{b.Get(name+".weight", width), b.Get(name+".bias", width)}
}

func (r *Run) OK() bool {
	if r.Err == nil {
		r.Err = r.Ctx.Err()
	}
	return r.Err == nil
}

func (r *Run) Read(w param) []float32 {
	if !r.OK() {
		return nil
	}
	var x []float32
	x, r.Err = r.model.Weights.Read(w)
	return x
}

func AddBias(x, bias []float32) {
	if len(bias) == 0 {
		return
	}
	for len(x) > 0 {
		for j, v := range bias {
			x[j] += v
		}
		x = x[len(bias):]
	}
}

func Add(x, y []float32) {
	if len(x) > 0 && len(y) > 0 {
		residual.GatedAdd(x, y, nil)
	}
}

func (r *Run) Linear(x []float32, l Projection) []float32 {
	if !r.OK() {
		return nil
	}
	y := make([]float32, len(x)/l.In*l.Out)
	r.Err = r.model.Device.Project(y, x, l.W, l.In, l.Out)
	AddBias(y, r.Read(l.B))
	return y
}

// All activations are time-major. Lower Conv1d weights [out,in,kernel]
// to a projection over windows in matching [in,kernel] order.
func (r *Run) Conv(x []float32, l Projection, size, left, stride, n int) []float32 {
	if !r.OK() {
		return nil
	}
	if size == 1 && stride == 1 {
		return r.Linear(x, l)
	}
	y := make([]float32, n*l.Out)
	const batch = 1024
	buf := make([]float32, min(batch, n)*l.In)
	for start := 0; start < n; start += batch {
		if !r.OK() {
			return nil
		}
		count := min(n-start, batch)
		tmp := buf[:count*l.In]
		convolution.Windows(tmp, x, l.In/size, size, stride, 1, start*stride-left)
		r.Err = r.model.Device.Project(y[start*l.Out:][:count*l.Out], tmp, l.W, l.In, l.Out)
	}
	AddBias(y, r.Read(l.B))
	return y
}

func (r *Run) Norm(x []float32, l LayerNorm, eps float32) []float32 {
	g, b := r.Read(l.gain), r.Read(l.bias)
	if !r.OK() {
		return nil
	}
	y := make([]float32, len(x))
	normalization.Rows(y, x, g, b, len(g), eps)
	return y
}

func (r *Run) Attend(q, k, v []float32, heads, d int) {
	if r.OK() {
		r.Err = r.model.Device.GroupedAttention(q, k, v, heads, heads, d, 0, float32(1/math.Sqrt(float64(d))), false)
	}
}

type geluDevice interface {
	GELU(dst, x, bias []float32, up, down param, h, m int, approximate bool) error
}

func (r *Run) GELU(x []float32, up, down Projection) []float32 {
	if !r.OK() {
		return nil
	}
	if g, ok := r.model.Device.(geluDevice); ok {
		bias := r.Read(up.B)
		if !r.OK() {
			return nil
		}
		y := make([]float32, len(x))
		r.Err = g.GELU(y, x, bias, up.W, down.W, up.In, up.Out, false)
		AddBias(y, r.Read(down.B))
		return y
	}
	y := r.Linear(x, up)
	activation.GELU(y, false)
	return r.Linear(y, down)
}

func (b *Binder) RMS(name string, width int) LayerNorm {
	return LayerNorm{gain: b.Get(name+".weight", width)}
}

type gatedDevice interface {
	Gated(dst, x []float32, gate, up, down param, h, m int, gelu bool) error
}

func (r *Run) SwiGLU(x []float32, gate, up, down Projection) []float32 {
	if !r.OK() {
		return nil
	}
	if g, ok := r.model.Device.(gatedDevice); ok {
		y := make([]float32, len(x))
		r.Err = g.Gated(y, x, gate.W, up.W, down.W, gate.In, gate.Out, false)
		return y
	}
	a, b := r.Linear(x, gate), r.Linear(x, up)
	if !r.OK() {
		return nil
	}
	activation.Gate(a, a, b, gate.Out)
	return r.Linear(a, down)
}

type temporalDevice interface {
	Temporal(dst, x, matrix []float32, source param, in, out int) error
}

func (r *Run) Temporal(dst, x, matrix []float32, source param, in, out int) {
	if !r.OK() {
		return
	}
	if g, ok := r.model.Device.(temporalDevice); ok {
		r.Err = g.Temporal(dst, x, matrix, source, in, out)
		return
	}
	dense.Multiply(dst, x, matrix, len(x)/in, out, in)
}
