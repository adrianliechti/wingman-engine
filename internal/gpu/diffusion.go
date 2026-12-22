//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
)

// Denoise keeps the hidden rows resident for all transformer layers. Each
// command list consumes one layer's weights before reusing the stream slots.
// The two wide MLP buffers double as the attention and key workspaces.
func (g *Device) Denoise(x, modulation, rotations []float32, layers []qwenimage.Layer, eps float32) (bool, error) {
	h := len(modulation) / 4
	n := len(x) / h
	// Bound the two wide MLP buffers to 192 MiB each at 12,288 channels.
	if n > 4096 {
		return false, nil
	}
	d := layers[0].QNorm.Count
	heads, m := h/d, layers[0].Up.Count/h
	if err := g.upload(&g.input, x); err != nil {
		return false, err
	}
	if err := g.upload(&g.mod, modulation); err != nil {
		return false, err
	}
	if err := g.upload(&g.rot, rotations); err != nil {
		return false, err
	}
	for _, b := range []*deviceBuffer{&g.output, &g.value} {
		if err := g.reserve(b, 4*n*h); err != nil {
			return false, err
		}
	}
	for _, b := range []*deviceBuffer{&g.tmp, &g.aux} {
		if err := g.reserve(b, 4*n*m); err != nil {
			return false, err
		}
	}
	state, norm, tmp, aux := g.input.ptr, g.output.ptr, g.tmp.ptr, g.aux.ptr
	modulate := func(index int) C.wm_op {
		// Metal requires both inputs bound even when normalization only reads x.
		op := C.wm_op{kind: C.NORMALIZATION_MODULATE, groups: 1, out: norm, x: state, y: state, weight: g.mod.ptr,
			params: C.wm_params{width: C.uint(h), state: C.uint(index), eps: C.float(eps), xStep: C.uint(h), outStep: C.uint(h)}}
		if index%2 != 0 {
			op.out, op.y, op.params.yStep, op.groups = state, norm, C.uint(h), C.uint((h+31)/32)
		}
		return op
	}
	rotate := func(out, in buffer, gain deviceWeight, offset int) C.wm_op {
		return C.wm_op{kind: C.ATTENTION_IMAGE_QK, groups: C.uint(heads), out: out, x: in, y: g.rot.ptr, weight: gain.ptr,
			params: C.wm_params{width: C.uint(d), format: gain.format, state: C.uint(offset), eps: C.float(eps),
				xStep: C.uint(h), outStep: C.uint(h), yStep: C.uint(d)}}
	}
	for i, b := range layers {
		var weights [9]deviceWeight
		for slot, p := range [...]checkpoint.Visual{b.Q, b.K, b.V, b.O, b.Gate, b.Up, b.Down, b.QNorm, b.KNorm} {
			w, err := g.matrix(slot, p)
			if err != nil {
				return false, err
			}
			weights[slot] = w
		}
		pre := len(b.PrefixK) / h
		if err := g.reserve(&g.query, 4*(n+2*pre)*h); err != nil {
			return false, err
		}
		if pre > 0 {
			g.prefix = append(append(g.prefix[:0], b.PrefixK...), b.PrefixV...)
			if err := g.upload(&g.query, g.prefix); err != nil {
				return false, err
			}
		}
		ops := []C.wm_op{
			modulate(0),
			projection(tmp, norm, weights[0], h, h),
			projection(aux, norm, weights[1], h, h),
			projection(g.value.ptr, norm, weights[2], h, h),
			rotate(g.query.ptr, tmp, weights[7], 2*pre*h),
			rotate(aux, aux, weights[8], 0),
			{kind: C.ATTENTION_GROUPED, groups: C.uint((n + 3) / 4 * heads), out: tmp, x: g.query.ptr, y: aux, weight: g.value.ptr,
				params: C.wm_params{width: C.uint(d), slots: C.uint(heads), stride: C.uint(h), headsPerKV: 1,
					elements: C.uint(n), bidirectional: 1, window: C.uint(pre), state: C.uint(n + pre), queryScale: C.float(1 / math.Sqrt(float64(d)))}},
			projection(norm, tmp, weights[3], h, h),
			modulate(1), modulate(2),
			projection(tmp, norm, weights[4], h, m),
			projection(aux, norm, weights[5], h, m),
			{kind: C.ACTIVATION_GATE, groups: C.uint((m + 31) / 32), out: tmp, x: tmp, y: aux,
				params: C.wm_params{width: C.uint(m), xStep: C.uint(m), yStep: C.uint(m), outStep: C.uint(m)}},
			projection(norm, tmp, weights[6], m, h),
			modulate(3),
		}
		var dst []float32
		if i+1 == len(layers) {
			dst = x
		}
		if err := g.run(ops, dst, n, 0); err != nil {
			return false, err
		}
	}
	return true, nil
}

func (g *Device) Convolve(dst, x, bias, gain []float32, weight checkpoint.Visual, width, height, in, out, size, step int) error {
	if size == 3 {
		if err := g.upload(&g.input, x); err != nil {
			return err
		}
		if len(gain) > 0 {
			if err := g.upload(&g.aux, gain); err != nil {
				return err
			}
			norm := C.wm_op{kind: C.NORMALIZATION_IMAGE, groups: C.uint(width * height), out: g.input.ptr, x: g.input.ptr, y: g.aux.ptr, params: C.wm_params{width: C.uint(in)}}
			if err := g.run([]C.wm_op{norm}, nil, 1, 0); err != nil {
				return err
			}
		}
	} else if err := g.reserve(&g.input, 4*min(width*height, deviceBatch)*in); err != nil {
		return err
	}
	if err := g.upload(&g.aux, bias); err != nil {
		return err
	}
	w, err := g.matrix(0, weight)
	if err != nil {
		return err
	}
	rows := width * height * step * step
	if err := g.reserve(&g.output, 4*min(deviceBatch, rows)*out); err != nil {
		return err
	}
	for i := 0; i < rows; i += deviceBatch {
		n := min(rows-i, deviceBatch)
		var ops []C.wm_op
		src := g.input.ptr
		if size == 3 {
			if err := g.reserve(&g.tmp, 4*n*in*9); err != nil {
				return err
			}
			ops = append(ops, C.wm_op{kind: C.CONVOLUTION_PATCH, groups: C.uint((in + 31) / 32), out: g.tmp.ptr, x: src,
				params: C.wm_params{width: C.uint(in), stride: C.uint(width), window: C.uint(height), state: C.uint(step), outStep: C.uint(in * 9)}})
			src = g.tmp.ptr
		} else {
			// Pointwise convolutions need only the current rows.
			if err := g.upload(&g.input, x[i*in:][:n*in]); err != nil {
				return err
			}
		}
		ops = append(ops, projection(g.output.ptr, src, w, in*size*size, out),
			C.wm_op{kind: C.RESIDUAL_ADD, groups: C.uint((out + 31) / 32), out: g.output.ptr, x: g.output.ptr, y: g.aux.ptr,
				params: C.wm_params{width: C.uint(out), outStep: C.uint(out), xStep: C.uint(out)}})
		if err := g.run(ops, dst[i*out:][:n*out], n, i); err != nil {
			return err
		}
	}
	return nil
}
