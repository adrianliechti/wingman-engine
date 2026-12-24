//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

func projection(dst, x buffer, w deviceWeight, in, out int) C.wm_op {
	op := C.wm_op{kind: C.PROJECTION_DENSE, groups: C.uint(out), out: dst, x: x, weight: w.ptr,
		params: C.wm_params{width: C.uint(in), format: w.format, elements: w.elements, xStep: C.uint(in), outStep: C.uint(out)}}
	if w.format == C.WM_NVFP4 {
		// Take the path for projections that feed a packed KV cache. The
		// default rounds activations to FP16, which Muse's encoder amplifies.
		op.params.kvBits = 8
	}
	return op
}

func (g *Device) Project(dst, x []float32, p checkpoint.Visual, in, out int) error {
	if err := g.prepare(len(x)/in, in, out); err != nil {
		return err
	}
	w, err := g.matrix(0, p)
	if err != nil {
		return err
	}
	op := projection(g.output.ptr, g.input.ptr, w, in, out)
	return g.batches(dst, x, in, out, []C.wm_op{op})
}

// Tiled projections need multiples of 64. SigLIP towers use 4,304 hidden
// units, so extend both matrices with zeros instead of using scalar kernels.
func tiled(n int) int { return (n + 63) / 64 * 64 }

func (g *Device) Gated(dst, x []float32, gate, up, down checkpoint.Visual, h, m int, gelu bool) error {
	rows, cols := len(x)/h, m
	m = tiled(m)
	if err := g.prepare(rows, h, h); err != nil {
		return err
	}
	for _, b := range []*deviceBuffer{&g.tmp, &g.aux} {
		if err := g.reserve(b, 4*min(rows, deviceBatch)*m); err != nil {
			return err
		}
	}
	var w [3]deviceWeight
	for i, p := range []checkpoint.Visual{gate, up} {
		var err error
		w[i], err = g.padded(i, p, h, m, h)
		if err != nil {
			return err
		}
	}
	var err error
	w[2], err = g.padded(2, down, cols, h, m)
	if err != nil {
		return err
	}
	ops := []C.wm_op{
		projection(g.tmp.ptr, g.input.ptr, w[0], h, m),
		projection(g.aux.ptr, g.input.ptr, w[1], h, m),
		{kind: C.ACTIVATION_GATE, groups: C.uint((m + 31) / 32), out: g.tmp.ptr, x: g.tmp.ptr, y: g.aux.ptr,
			params: C.wm_params{width: C.uint(m), xStep: C.uint(m), yStep: C.uint(m), outStep: C.uint(m)}},
		projection(g.output.ptr, g.tmp.ptr, w[2], m, h),
	}
	if gelu {
		ops[2].kind = C.ACTIVATION_GEGLU
	}
	return g.batches(dst, x, h, h, ops)
}

// Keep the wider intermediate activations on the device between projections.
func (g *Device) GELU(dst, x, bias []float32, up, down checkpoint.Visual, h, m int, approximate bool) error {
	rows := len(x) / h
	if err := g.prepare(rows, h, h); err != nil {
		return err
	}
	pitch := tiled(m)
	if err := g.reserve(&g.tmp, 4*min(rows, deviceBatch)*pitch); err != nil {
		return err
	}
	if err := g.upload(&g.aux, bias); err != nil {
		return err
	}
	a, err := g.padded(0, up, h, pitch, h)
	if err != nil {
		return err
	}
	b, err := g.padded(1, down, m, h, pitch)
	if err != nil {
		return err
	}
	act := C.wm_op{kind: C.ACTIVATION_GELU, groups: C.uint((m + 31) / 32), out: g.tmp.ptr, x: g.tmp.ptr, y: g.aux.ptr,
		params: C.wm_params{width: C.uint(m), xStep: C.uint(pitch), outStep: C.uint(pitch)}}
	if approximate {
		act.params.state = 1
	}
	ops := []C.wm_op{
		projection(g.tmp.ptr, g.input.ptr, a, h, pitch),
		act,
		projection(g.output.ptr, g.tmp.ptr, b, pitch, h),
	}
	return g.batches(dst, x, h, h, ops)
}

// Apply the adapter without merging or replacing the shared checkpoint.
// Keep both low-rank projections and their sum on the device.
func (g *Device) LoRA(dst, x []float32, w checkpoint.Visual, a checkpoint.Adapter, in, out int) error {
	rows := len(x) / in
	if err := g.prepare(rows, in, out); err != nil {
		return err
	}
	if err := g.reserve(&g.tmp, 4*min(rows, deviceBatch)*a.Rank); err != nil {
		return err
	}
	if err := g.reserve(&g.aux, 4*min(rows, deviceBatch)*out); err != nil {
		return err
	}
	base, err := g.matrix(0, w)
	if err != nil {
		return err
	}
	low, err := g.matrix(1, a.A)
	if err != nil {
		return err
	}
	high, err := g.matrix(2, a.B)
	if err != nil {
		return err
	}
	ops := []C.wm_op{
		projection(g.output.ptr, g.input.ptr, base, in, out),
		projection(g.tmp.ptr, g.input.ptr, low, in, a.Rank),
		projection(g.aux.ptr, g.tmp.ptr, high, a.Rank, out),
		{kind: C.RESIDUAL_ADD, groups: C.uint((out + 31) / 32), out: g.output.ptr, x: g.output.ptr, y: g.aux.ptr,
			params: C.wm_params{width: C.uint(out), xStep: C.uint(out), yStep: C.uint(out), outStep: C.uint(out)}},
	}
	return g.batches(dst, x, in, out, ops)
}
