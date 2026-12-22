//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

// Temporal applies an optional Snake activation, then a dilated Conv1d.
// The normalized weights have layout [out,tap,in]. Keep the full input on
// device across tiles, including taps that straddle two adjacent tiles.
func (g *Device) Temporal(dst, x, w, alpha []float32, in, out, size, dilation int) error {
	n, k := len(x)/in, in*size
	if err := g.upload(&g.input, x); err != nil {
		return err
	}
	if len(alpha) > 0 {
		if err := g.upload(&g.aux, alpha); err != nil {
			return err
		}
		act := C.wm_op{kind: C.ACTIVATION_SNAKE, groups: C.uint(min(4096, (len(x)+31)/32)), out: g.input.ptr, x: g.input.ptr, y: g.aux.ptr,
			params: C.wm_params{width: C.uint(len(x)), stride: C.uint(in)}}
		if err := g.run([]C.wm_op{act}, nil, 1, 0); err != nil {
			return err
		}
	}
	if err := g.upload(&g.weights[0], w); err != nil {
		return err
	}
	// Bound expanded windows to 32 MiB for long clips.
	tile := min(n, 8192, max(1, (8<<20)/k))
	if err := g.reserve(&g.tmp, 4*tile*k); err != nil {
		return err
	}
	if err := g.reserve(&g.output, 4*tile*out); err != nil {
		return err
	}
	weight := deviceWeight{ptr: g.weights[0].ptr, elements: C.uint(len(w))}
	ops := []C.wm_op{
		{kind: C.CONVOLUTION_TEMPORAL, groups: C.uint((k + 31) / 32), out: g.tmp.ptr, x: g.input.ptr,
			params: C.wm_params{width: C.uint(in), window: C.uint(size), stride: C.uint(dilation), state: C.uint(n), outStep: C.uint(k)}},
		projection(g.output.ptr, g.tmp.ptr, weight, k, out),
	}
	for start := 0; start < n; start += tile {
		end := min(n, start+tile)
		if err := g.run(ops, dst[start*out:end*out], end-start, start); err != nil {
			return err
		}
	}
	return nil
}
