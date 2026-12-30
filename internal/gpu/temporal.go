//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import "github.com/adrianliechti/wingman-engine/internal/checkpoint"

// Temporal projects the audio decoder's causal windows. Keep the folded
// FP32 weights separate from the raw checkpoint tensor in the device cache.
func (g *Device) Temporal(dst, x, matrix []float32, source checkpoint.Visual, in, out int) error {
	if err := g.prepare(len(x)/in, in, out); err != nil {
		return err
	}
	t, _ := source.FloatTensor()
	key := weightKey{path: t.File, offset: t.Offset, count: len(matrix), folded: true}
	w, ok := g.cache[key]
	if !ok {
		b := &g.weights[0]
		if err := g.upload(b, matrix); err != nil {
			return err
		}
		w = deviceWeight{ptr: b.ptr, elements: C.uint(len(matrix))}
		if g.cache != nil && int64(b.bytes) <= g.budget {
			g.cache[key] = w
			g.budget -= int64(b.bytes)
			*b = deviceBuffer{}
		}
	}
	op := projection(g.output.ptr, g.input.ptr, w, in, out)
	return g.batches(dst, x, in, out, []C.wm_op{op})
}
