//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"math"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// A view starts at an offset in 32-bit elements.
type view struct {
	ptr    buffer
	offset int
}

func (v view) at(offset int) view { return view{v.ptr, v.offset + offset} }

// Metal binds a buffer with an offset. The other backends use addresses.
func bind(op C.wm_op, views ...view) C.wm_op {
	refs := [4]*buffer{&op.out, &op.x, &op.y, &op.weight}
	for i, v := range views {
		if Backend == "metal" {
			op.offset[i] = C.uint(v.offset)
		} else if v.offset != 0 {
			v.ptr = unsafe.Add(v.ptr, 4*v.offset)
		}
		*refs[i] = v.ptr
	}
	return op
}

// EncodeLayers keeps the hidden rows of an image encoder on the device for
// all layers. Matrices stream through the weight slots one layer at a time.
// The feed-forward block runs in slices to bound its wide activations.
func (g *Device) EncodeLayers(x []float32, t vision.Tower) (bool, error) {
	first := t.Layers[0]
	h, m := first.O.Out, first.Up.Out
	n, d := len(x)/h, h/t.Heads
	if d > 128 {
		return false, nil
	}
	pitch, slice := tiled(m), min(n, deviceBatch)
	fused, gated := first.K.In == 0, first.Gate.In != 0
	if err := g.upload(&g.input, x); err != nil {
		return false, err
	}
	if err := g.upload(&g.rot, unsafe.Slice(&t.Rotations[0].Cos, 2*len(t.Rotations))); err != nil {
		return false, err
	}
	// The operations refer to g.mod before its upload, so it must not grow.
	// A layer has at most 13 vectors of the hidden size and one of the MLP.
	sizes := map[*deviceBuffer]int{&g.output: n * h, &g.tmp: 3 * n * h, &g.aux: slice * pitch, &g.mod: 13*h + m}
	if fused {
		sizes[&g.query] = n * h
	}
	if gated {
		sizes[&g.value] = slice * pitch
	}
	for b, size := range sizes {
		if g.reserve(b, 4*size) != nil {
			// Separate operations need less memory. Free it for them.
			for b := range sizes {
				b.release()
			}
			return false, g.ctx.Err()
		}
	}
	state, norm, tmp := view{ptr: g.input.ptr}, view{ptr: g.output.ptr}, view{ptr: g.tmp.ptr}
	params, wide, gate := view{ptr: g.mod.ptr}, view{ptr: g.aux.ptr}, view{ptr: g.value.ptr}

	// Pack the vectors of a layer into one upload.
	var small []float32
	var problem error
	vector := func(p checkpoint.Visual, copies int) view {
		start := len(small)
		small = append(small, make([]float32, p.Count*copies)...)
		if problem == nil {
			problem = p.Read(small[start:], g.staging(p.Bytes()))
		}
		for i := 1; i < copies; i++ {
			copy(small[start+i*p.Count:], small[start:][:p.Count])
		}
		return params.at(start)
	}
	row := func(width int) C.wm_params {
		return C.wm_params{width: C.uint(width), xStep: C.uint(h), outStep: C.uint(h), eps: C.float(t.Epsilon)}
	}
	project := func(out, in view, w deviceWeight, from, to int) C.wm_op {
		return bind(projection(nil, nil, w, from, to), out, in, view{}, view{ptr: w.ptr})
	}
	bias := func(ops []C.wm_op, v view, l vision.Linear) []C.wm_op {
		if l.Bias.Count == 0 {
			return ops
		}
		p := row(l.Out)
		p.xStep, p.outStep = C.uint(l.Out), C.uint(l.Out)
		return append(ops, bind(C.wm_op{kind: C.RESIDUAL_ADD, groups: C.uint((l.Out + 31) / 32), params: p}, v, v, vector(l.Bias, 1)))
	}
	normalize := func(out, in view, v vision.Norm) C.wm_op {
		p := row(h)
		if v.Bias.Count > 0 {
			return bind(C.wm_op{kind: C.NORMALIZATION_INDEX, groups: 1, params: p}, out, in, vector(v.Gain, 1), vector(v.Bias, 1))
		}
		p.headsPerKV = 2
		return bind(C.wm_op{kind: C.NORMALIZATION_RMS, groups: 1, params: p}, out, in, vector(v.Gain, 1))
	}
	// Add an attention or feed-forward result to the hidden rows.
	accumulate := func(ops []C.wm_op, y view, post vision.Norm, scale checkpoint.Visual) []C.wm_op {
		if post.Gain.Count > 0 {
			ops = append(ops, normalize(norm, y, post))
			y = norm
		}
		p := row(h)
		p.yStep = C.uint(h)
		op := C.wm_op{kind: C.RESIDUAL_ADD, groups: C.uint((h + 31) / 32), params: p}
		if scale.Count == 0 {
			return append(ops, bind(op, state, state, y))
		}
		// An odd modulation gates the residual with the second of its vectors.
		op.kind, op.params.state = C.NORMALIZATION_MODULATE, 1
		return append(ops, bind(op, state, state, y, vector(scale, 2)))
	}
	for i, b := range t.Layers {
		small = small[:0]
		var w [7]deviceWeight
		for slot, l := range [...]vision.Linear{b.Q, b.K, b.V, b.O} {
			if l.In == 0 {
				continue
			}
			var err error
			if w[slot], err = g.matrix(slot, l.Weight); err != nil {
				return false, err
			}
		}
		for slot, l := range [...]vision.Linear{b.Up, b.Gate} {
			if l.In == 0 {
				continue
			}
			var err error
			if w[4+slot], err = g.padded(4+slot, l.Weight, h, pitch, h); err != nil {
				return false, err
			}
		}
		var err error
		if w[6], err = g.padded(6, b.Down.Weight, m, h, pitch); err != nil {
			return false, err
		}

		ops := []C.wm_op{normalize(norm, state, b.N1)}
		q, k, v, stride := tmp, tmp.at(n*h), tmp.at(2*n*h), h
		if fused {
			k, v, stride = tmp.at(h), tmp.at(2*h), 3*h
			ops = append(ops, project(tmp, norm, w[0], h, 3*h))
			ops = bias(ops, tmp, b.Q)
		} else {
			for j, l := range [...]vision.Linear{b.Q, b.K, b.V} {
				out := tmp.at(j * n * h)
				ops = append(ops, project(out, norm, w[j], h, h))
				ops = bias(ops, out, l)
			}
		}
		heads := func(kind C.wm_kernel, out, in, y view) C.wm_op {
			p := row(d)
			p.xStep = C.uint(stride)
			if out == in {
				p.outStep = p.xStep
			}
			return bind(C.wm_op{kind: kind, groups: C.uint(t.Heads), params: p}, out, in, y)
		}
		if t.Kind == vision.Gemma {
			// Unit RMS heads replace the usual 1/sqrt(d) attention scale.
			unit := func(v, gain view, mode C.uint, scale float64) {
				op := heads(C.NORMALIZATION_RMS, v, v, gain)
				op.params.headsPerKV, op.params.queryScale = mode, C.float(scale)
				ops = append(ops, op)
			}
			unit(q, vector(b.QNorm, t.Heads), 2, math.Sqrt(float64(d)))
			unit(k, vector(b.KNorm, t.Heads), 2, 0)
			unit(v, state, 1, 0)
		}
		query := q
		if fused {
			query = view{ptr: g.query.ptr}
		}
		for _, pair := range [][2]view{{query, q}, {k, k}} {
			op := heads(C.ATTENTION_ROTATE, pair[0], pair[1], view{ptr: g.rot.ptr})
			op.params.yStep, op.params.state = C.uint(d), C.uint(t.Pairing)
			ops = append(ops, op)
		}
		regions := t.Frames
		if b.Window {
			regions = t.Windows
		}
		both := C.uint(1)
		if t.Causal {
			both = 0
		}
		for _, r := range regions {
			rows := r[1] - r[0]
			ops = append(ops, bind(C.wm_op{kind: C.ATTENTION_GROUPED, groups: C.uint((rows + 3) / 4 * t.Heads),
				params: C.wm_params{width: C.uint(d), slots: C.uint(t.Heads), stride: C.uint(stride), headsPerKV: 1,
					elements: C.uint(rows), state: C.uint(rows), bidirectional: both, queryScale: C.float(1 / math.Sqrt(float64(d)))}},
				norm.at(r[0]*h), query.at(r[0]*h), k.at(r[0]*stride), v.at(r[0]*stride)))
		}
		ops = append(ops, project(tmp, norm, w[3], h, h))
		ops = bias(ops, tmp, b.O)
		ops = accumulate(ops, tmp, b.Post1, b.Scale1)
		ops = append(ops, normalize(norm, state, b.N2))

		p := row(m)
		p.xStep, p.outStep, p.yStep = C.uint(pitch), C.uint(pitch), C.uint(pitch)
		act := C.wm_op{kind: C.ACTIVATION_GELU, groups: C.uint((m + 31) / 32), params: p}
		if gated {
			act.kind = C.ACTIVATION_GATE
			if t.Kind == vision.Gemma {
				act.kind = C.ACTIVATION_GEGLU
			}
			act = bind(act, wide, gate, wide)
		} else {
			act.params.yStep = 0
			if t.Kind == vision.Qwen {
				act.params.state = 1
			}
			act = bind(act, wide, wide, vector(b.Up.Bias, 1))
		}
		// Reuse the wide buffers within the layer without waiting for
		// the device between slices. Only the last slice can be short.
		for j := 0; j < n; j += slice {
			start := len(ops)
			ops = append(ops, project(wide, norm.at(j*h), w[4], h, pitch))
			if gated {
				ops = append(ops, project(gate, norm.at(j*h), w[5], h, pitch))
			}
			ops = append(ops, act, project(tmp.at(j*h), wide, w[6], pitch, h))
			for k := start; k < len(ops); k++ {
				ops[k].params.batch = C.uint(min(slice, n-j))
			}
		}
		ops = bias(ops, tmp, b.Down)
		ops = accumulate(ops, tmp, b.Post2, b.Scale2)
		if problem != nil {
			return false, problem
		}
		if err := g.upload(&g.mod, small); err != nil {
			return false, err
		}
		var dst []float32
		if i+1 == len(t.Layers) {
			dst = x
		}
		if err := g.run(ops, dst, n, 0); err != nil {
			return false, err
		}
	}
	return true, nil
}
