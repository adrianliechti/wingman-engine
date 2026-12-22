//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package engine

// #include "native/gpu.h"
import "C"

import (
	"context"
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/jina"
)

func newJinaGPU(backend string) (jina.Device, error) {
	if backend != nativeBackend {
		return nil, fmt.Errorf("this build supports %s, requested %s", nativeBackend, backend)
	}
	device, err := openNativeDevice()
	if err != nil {
		return nil, err
	}
	g := &imageGPU{ctx: context.Background(), device: device, owned: true}
	g.CacheWeights(true)
	return g, nil
}

func (g *imageGPU) SetContext(ctx context.Context) { g.ctx = ctx }

// Apply the adapter without merging or replacing the shared checkpoint.
// Keep both low-rank projections and their sum on the device.
func (g *imageGPU) LoRA(dst, x []float32, w checkpoint.Visual, a jina.Adapter, in, out int) error {
	rows := len(x) / in
	if err := g.prepare(rows, in, out); err != nil {
		return err
	}
	if err := g.reserve(&g.tmp, 4*min(rows, imageBatch)*a.Rank); err != nil {
		return err
	}
	if err := g.reserve(&g.aux, 4*min(rows, imageBatch)*out); err != nil {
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
		imageProjection(g.output.ptr, g.input.ptr, base, in, out),
		imageProjection(g.tmp.ptr, g.input.ptr, low, in, a.Rank),
		imageProjection(g.aux.ptr, g.tmp.ptr, high, a.Rank, out),
		{kind: C.ADD, groups: C.uint((out + 31) / 32), out: g.output.ptr, x: g.output.ptr, y: g.aux.ptr,
			params: C.wm_params{width: C.uint(out), xStep: C.uint(out), yStep: C.uint(out), outStep: C.uint(out)}},
	}
	return g.batches(dst, x, in, out, ops)
}

func (g *imageGPU) Causal(q, k, v []float32, heads, kvHeads, d, window int, scale float32) error {
	return g.attention(q, k, v, heads, kvHeads, d, window, scale, true)
}
