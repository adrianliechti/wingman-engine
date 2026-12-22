package cpu

import (
	"context"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
)

// Device executes encoder operations over host buffers. The model owns the
// shared weight cache. Low-rank projections use request-local scratch.
type Device struct {
	cache      *checkpoint.FloatCache
	ctx        context.Context
	low, delta []float32
}

// NewEncoderDevice borrows the model's weight cache for its lifetime.
func NewEncoderDevice(cache *checkpoint.FloatCache) *Device {
	return &Device{cache: cache, ctx: context.Background()}
}

func (d *Device) SetContext(ctx context.Context) {
	d.ctx = ctx
	d.low, d.delta = nil, nil
}

func (d *Device) Close() {
	*d = Device{}
}

func (d *Device) Project(dst, x []float32, w checkpoint.Visual, in, out int) error {
	if err := d.ctx.Err(); err != nil {
		return err
	}
	weights, err := d.cache.Read(w)
	if err != nil {
		return err
	}
	dense.Multiply(dst, x, weights, len(x)/in, out, in)
	return nil
}

func (d *Device) LoRA(dst, x []float32, w checkpoint.Visual, a checkpoint.Adapter, in, out int) error {
	if err := d.Project(dst, x, w, in, out); err != nil {
		return err
	}
	d.low = resizeFloats(d.low, len(x)/in*a.Rank)
	d.delta = resizeFloats(d.delta, len(dst))
	if err := d.Project(d.low, x, a.A, in, a.Rank); err != nil {
		return err
	}
	if err := d.Project(d.delta, d.low, a.B, a.Rank, out); err != nil {
		return err
	}
	for i, v := range d.delta {
		dst[i] += v
	}
	return nil
}

func (d *Device) GroupedAttention(q, k, v []float32, heads, kvHeads, dim, window int, scale float32, causal bool) error {
	attention.Grouped(d.ctx, q, k, v, heads, kvHeads, dim, window, scale, causal)
	return d.ctx.Err()
}
