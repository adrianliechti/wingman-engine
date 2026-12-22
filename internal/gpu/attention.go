//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"fmt"
	"math"
	"slices"
)

func (g *Device) Attention(q, k, v, pk, pv []float32, heads, kvHeads, d int, causal bool) error {
	if len(pk) > 0 {
		k = slices.Concat(pk, k)
		v = slices.Concat(pv, v)
	}
	return g.GroupedAttention(q, k, v, heads, kvHeads, d, 0, float32(1/math.Sqrt(float64(d))), causal)
}

// The final query sees the last key. Earlier causal queries stop one key
// sooner per row, even when K/V include a previous batch of text.
func (g *Device) GroupedAttention(q, k, v []float32, heads, kvHeads, d, window int, scale float32, causal bool) error {
	if err := g.upload(&g.input, q); err != nil {
		return err
	}
	if err := g.reserve(&g.output, len(q)*4); err != nil {
		return err
	}
	if err := g.upload(&g.tmp, k); err != nil {
		return err
	}
	if err := g.upload(&g.aux, v); err != nil {
		return err
	}
	rows, keys := len(q)/(heads*d), len(k)/(kvHeads*d)
	op := C.wm_op{kind: C.ATTENTION_GROUPED, groups: C.uint((rows + 3) / 4 * heads), out: g.output.ptr, x: g.input.ptr, y: g.tmp.ptr, weight: g.aux.ptr,
		params: C.wm_params{width: C.uint(d), slots: C.uint(heads), elements: C.uint(rows), stride: C.uint(kvHeads * d),
			headsPerKV: C.uint(heads / kvHeads), state: C.uint(keys), window: C.uint(window), queryScale: C.float(scale)}}
	if !causal {
		op.params.bidirectional = 1
	}
	if d > 128 {
		if !causal || d > 512 {
			return fmt.Errorf("unsupported attention head width %d", d)
		}
		op.kind, op.groups, op.params.state = C.ATTENTION_CAUSAL, C.uint(rows*heads), C.uint(keys-rows)
	}
	return g.run([]C.wm_op{op}, q, 1, 0)
}

// RelativeAttention applies the two learned query biases and a projected
// relative position for each query/key offset. Heads have 64 channels.
func (g *Device) RelativeAttention(q, k, v, pos, u, b []float32, heads int) error {
	n := len(q) / (heads * 64)
	g.prefix = append(g.prefix[:0], q...)
	g.prefix = append(g.prefix, u...)
	g.prefix = append(g.prefix, b...)
	if err := g.upload(&g.input, g.prefix); err != nil {
		return err
	}
	g.prefix = append(g.prefix[:0], k...)
	g.prefix = append(g.prefix, pos...)
	if err := g.upload(&g.tmp, g.prefix); err != nil {
		return err
	}
	if err := g.upload(&g.aux, v); err != nil {
		return err
	}
	if err := g.reserve(&g.output, len(q)*4); err != nil {
		return err
	}
	op := C.wm_op{kind: C.ATTENTION_RELATIVE, groups: C.uint(heads * n), out: g.output.ptr, x: g.input.ptr, y: g.tmp.ptr, weight: g.aux.ptr,
		params: C.wm_params{slots: C.uint(heads), elements: C.uint(n)}}
	return g.run([]C.wm_op{op}, q, 1, 0)
}
