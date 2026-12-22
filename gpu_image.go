//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package engine

// #include "native/gpu.h"
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// Bound scratch space for streamed projections and decoder patches.
const imageBatch = 1024

type imageBuffer struct {
	ptr   buffer
	bytes int
}

func (b *imageBuffer) release() {
	if b.ptr != nil {
		C.wm_release(b.ptr)
		*b = imageBuffer{}
	}
}

type imageKey struct {
	path   string
	offset int64
}

type imageGPU struct {
	ctx                     context.Context
	device                  buffer
	owned                   bool
	input, output, tmp, aux imageBuffer
	weights                 [9]imageBuffer
	mod, rot, query, value  imageBuffer
	prefix                  []float32
	cache                   map[imageKey]deviceWeight
	bits                    int
	packing                 imageBuffer
	budget                  int64
	raw                     []byte
	expanded                []float32
}

func newImageGPU(ctx context.Context, backend string, bits int) (qwenimage.Device, error) {
	if backend != nativeBackend {
		return nil, fmt.Errorf("this build supports %s image generation, requested %s", nativeBackend, backend)
	}
	device, err := openNativeDevice()
	if err != nil {
		return nil, err
	}
	return &imageGPU{ctx: ctx, device: device, owned: true, bits: bits}, nil
}

// A prompt's image encoder borrows the language model device while the
// engine slot is held. Its scratch is freed before text prefill.
func (b *nativeGPU) visionDevice(ctx context.Context) vision.Device {
	return &imageGPU{ctx: ctx, device: b.device}
}

func (g *imageGPU) Close() {
	g.CacheWeights(false)
	g.input.release()
	g.output.release()
	g.tmp.release()
	g.aux.release()
	if g.owned {
		C.wm_close(g.device)
	}
}

func (g *imageGPU) CacheWeights(on bool) {
	// Don't charge large text staging buffers to the much smaller first
	// quantized matrices, or keep the transformer scratch for the decoder.
	for i := range g.weights {
		g.weights[i].release()
	}
	for _, p := range g.cache {
		C.wm_release(p.ptr)
	}
	g.cache = nil
	g.budget = 0
	g.mod.release()
	g.rot.release()
	g.query.release()
	g.value.release()
	g.packing.release()
	g.prefix = nil
	if on {
		g.cache = make(map[imageKey]deviceWeight)
		g.budget = int64(C.wm_image_budget(g.device))
	}
}

func (g *imageGPU) reserve(b *imageBuffer, bytes int) error {
	if err := g.ctx.Err(); err != nil {
		return err
	}
	if b.bytes >= bytes {
		return nil
	}
	b.release()
	b.ptr = C.wm_buffer(g.device, nil, C.size_t(bytes))
	if b.ptr == nil {
		return fmt.Errorf("%s image buffer allocation failed (%d bytes)", nativeBackend, bytes)
	}
	b.bytes = bytes
	return nil
}

func (g *imageGPU) upload(b *imageBuffer, x []float32) error {
	if err := g.reserve(b, len(x)*4); err != nil {
		return err
	}
	if C.wm_write(g.device, b.ptr, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)) != 0 {
		return fmt.Errorf("%s image upload failed", nativeBackend)
	}
	return nil
}

func (g *imageGPU) staging(n int) []byte {
	if cap(g.raw) < n {
		g.raw = make([]byte, n)
	}
	return g.raw[:n]
}

// Stream single-use matrices in source precision. On unified memory read
// straight into a shared Metal buffer. Reserve the cache only for repeated
// weights and stream the excess through the same scratch slots.
func (g *imageGPU) matrix(slot int, p checkpoint.Visual) (deviceWeight, error) {
	var w deviceWeight
	t, raw := p.FloatTensor()
	b := &g.weights[slot]
	w.elements = C.uint(p.Count)
	if !raw {
		if cap(g.expanded) < p.Count {
			g.expanded = make([]float32, p.Count)
		}
		data := g.expanded[:p.Count]
		if err := p.Read(data, g.staging(p.Bytes())); err != nil {
			return w, err
		}
		if err := g.upload(b, data); err != nil {
			return w, err
		}
		w.ptr = b.ptr
		return w, nil
	}
	switch t.DType {
	case "BF16":
		w.format = 1
	case "F16":
		w.format = 2
	}
	key := imageKey{t.File, t.Offset}
	if cached, ok := g.cache[key]; ok {
		return cached, nil
	}
	// Jina caches source matrices. Only the diffusion transformer enables
	// packing, which skips small input and output projections.
	pack := g.cache != nil && len(t.Shape) == 2 && min(t.Shape[0], t.Shape[1]) >= 256 && t.Packed(g.bits) && !t.Q4Group64
	if pack {
		b = &g.packing
	}
	if err := g.reserve(b, int(t.Size)); err != nil {
		return w, err
	}
	w.ptr = b.ptr
	ptr := C.wm_contents(w.ptr)
	var data []byte
	if ptr != nil {
		data = unsafe.Slice((*byte)(ptr), int(t.Size))
	} else {
		data = g.staging(int(t.Size))
	}
	f, err := os.Open(t.File)
	if err != nil {
		return w, err
	}
	_, err = f.ReadAt(data, t.Offset)
	f.Close()
	if err != nil {
		return w, err
	}
	if ptr == nil && C.wm_write(g.device, w.ptr, unsafe.Pointer(&data[0]), C.size_t(t.Size)) != 0 {
		return w, fmt.Errorf("%s image weight upload failed", nativeBackend)
	}
	if pack {
		b = &g.weights[slot]
		if err := g.reserve(b, int(t.Bytes(g.bits))); err != nil {
			return w, err
		}
		group := 64
		if g.bits == 4 {
			group = 32
		}
		op := C.wm_op{kind: C.IMAGE_PACK, groups: C.uint(p.Count / group), out: b.ptr, weight: w.ptr,
			params: C.wm_params{format: w.format, elements: w.elements, width: C.uint(g.bits)}}
		if err := g.run([]C.wm_op{op}, nil, 1, 0); err != nil {
			return w, err
		}
		w.ptr, w.format = b.ptr, C.uint(g.bits)
	}
	if int64(b.bytes) <= g.budget && g.cache != nil {
		g.cache[key] = w
		g.budget -= int64(b.bytes)
		*b = imageBuffer{}
	}
	return w, nil
}

func imageProjection(dst, x buffer, w deviceWeight, in, out int) C.wm_op {
	return C.wm_op{kind: C.PROJECT, groups: C.uint(out), out: dst, x: x, weight: w.ptr,
		params: C.wm_params{width: C.uint(in), format: w.format, elements: w.elements, xStep: C.uint(in), outStep: C.uint(out)}}
}

func (g *imageGPU) run(ops []C.wm_op, dst []float32, rows, pos int) error {
	if err := g.ctx.Err(); err != nil {
		return err
	}
	var msg [C.WM_ERROR_SIZE]C.char
	if C.wm_run(g.device, &ops[0], C.int(len(ops)), nil, C.int(rows), C.int(pos), (*C.float)(unsafe.SliceData(dst)), C.size_t(4*len(dst)), &msg[0]) != 0 {
		return errors.New(C.GoString(&msg[0]))
	}
	return nil
}

func (g *imageGPU) batches(dst, x []float32, in, out int, ops []C.wm_op) error {
	rows := len(x) / in
	for i := 0; i < rows; i += imageBatch {
		n := min(rows-i, imageBatch)
		if err := g.upload(&g.input, x[i*in:][:n*in]); err != nil {
			return err
		}
		if err := g.run(ops, dst[i*out:][:n*out], n, i); err != nil {
			return err
		}
	}
	return nil
}

func (g *imageGPU) prepare(rows, in, out int) error {
	rows = min(rows, imageBatch)
	if err := g.reserve(&g.input, 4*rows*in); err != nil {
		return err
	}
	return g.reserve(&g.output, 4*rows*out)
}

func (g *imageGPU) Project(dst, x []float32, p checkpoint.Visual, in, out int) error {
	if err := g.prepare(len(x)/in, in, out); err != nil {
		return err
	}
	w, err := g.matrix(0, p)
	if err != nil {
		return err
	}
	op := imageProjection(g.output.ptr, g.input.ptr, w, in, out)
	return g.batches(dst, x, in, out, []C.wm_op{op})
}

func (g *imageGPU) Gated(dst, x []float32, gate, up, down checkpoint.Visual, h, m int, gelu bool) error {
	rows := len(x) / h
	if err := g.prepare(rows, h, h); err != nil {
		return err
	}
	for _, b := range []*imageBuffer{&g.tmp, &g.aux} {
		if err := g.reserve(b, 4*min(rows, imageBatch)*m); err != nil {
			return err
		}
	}
	var w [3]deviceWeight
	for i, p := range []checkpoint.Visual{gate, up, down} {
		var err error
		w[i], err = g.matrix(i, p)
		if err != nil {
			return err
		}
	}
	ops := []C.wm_op{
		imageProjection(g.tmp.ptr, g.input.ptr, w[0], h, m),
		imageProjection(g.aux.ptr, g.input.ptr, w[1], h, m),
		{kind: C.GATE, groups: C.uint((m + 31) / 32), out: g.tmp.ptr, x: g.tmp.ptr, y: g.aux.ptr,
			params: C.wm_params{width: C.uint(m), xStep: C.uint(m), yStep: C.uint(m), outStep: C.uint(m)}},
		imageProjection(g.output.ptr, g.tmp.ptr, w[2], m, h),
	}
	if gelu {
		ops[2].kind = C.GEGLU
	}
	return g.batches(dst, x, h, h, ops)
}

// Keep the wider intermediate activations on the device between projections.
func (g *imageGPU) GELU(dst, x, bias []float32, up, down checkpoint.Visual, h, m int, approximate bool) error {
	rows := len(x) / h
	if err := g.prepare(rows, h, h); err != nil {
		return err
	}
	if err := g.reserve(&g.tmp, 4*min(rows, imageBatch)*m); err != nil {
		return err
	}
	if err := g.upload(&g.aux, bias); err != nil {
		return err
	}
	a, err := g.matrix(0, up)
	if err != nil {
		return err
	}
	b, err := g.matrix(1, down)
	if err != nil {
		return err
	}
	act := C.wm_op{kind: C.IMAGE_GELU, groups: C.uint((m + 31) / 32), out: g.tmp.ptr, x: g.tmp.ptr, y: g.aux.ptr,
		params: C.wm_params{width: C.uint(m), xStep: C.uint(m), outStep: C.uint(m)}}
	if approximate {
		act.params.state = 1
	}
	ops := []C.wm_op{
		imageProjection(g.tmp.ptr, g.input.ptr, a, h, m),
		act,
		imageProjection(g.output.ptr, g.tmp.ptr, b, m, h),
	}
	return g.batches(dst, x, h, h, ops)
}

func (g *imageGPU) Attention(q, k, v, pk, pv []float32, heads, kvHeads, d int, causal bool) error {
	if len(pk) > 0 {
		k = slices.Concat(pk, k)
		v = slices.Concat(pv, v)
	}
	return g.attention(q, k, v, heads, kvHeads, d, 0, float32(1/math.Sqrt(float64(d))), causal)
}

// The final query sees the last key. Earlier causal queries stop one key
// sooner per row, even when K/V include a previous batch of text.
func (g *imageGPU) attention(q, k, v []float32, heads, kvHeads, d, window int, scale float32, causal bool) error {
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
	op := C.wm_op{kind: C.IMAGE_ATTENTION, groups: C.uint((rows + 3) / 4 * heads), out: g.output.ptr, x: g.input.ptr, y: g.tmp.ptr, weight: g.aux.ptr,
		params: C.wm_params{width: C.uint(d), slots: C.uint(heads), elements: C.uint(rows), stride: C.uint(kvHeads * d),
			headsPerKV: C.uint(heads / kvHeads), state: C.uint(keys), window: C.uint(window), queryScale: C.float(scale)}}
	if !causal {
		op.params.bidirectional = 1
	}
	if d > 128 {
		if !causal || d > 512 {
			return fmt.Errorf("unsupported attention head width %d", d)
		}
		op.kind, op.groups, op.params.state = C.CAUSAL_ATTENTION, C.uint(rows*heads), C.uint(keys-rows)
	}
	return g.run([]C.wm_op{op}, q, 1, 0)
}

// Denoise keeps the hidden rows resident for all transformer layers. Each
// command list consumes one layer's weights before reusing the stream slots.
// The two wide MLP buffers double as the attention and key workspaces.
func (g *imageGPU) Denoise(x, modulation, rotations []float32, layers []qwenimage.Layer, eps float32) (bool, error) {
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
	for _, b := range []*imageBuffer{&g.output, &g.value} {
		if err := g.reserve(b, 4*n*h); err != nil {
			return false, err
		}
	}
	for _, b := range []*imageBuffer{&g.tmp, &g.aux} {
		if err := g.reserve(b, 4*n*m); err != nil {
			return false, err
		}
	}
	state, norm, tmp, aux := g.input.ptr, g.output.ptr, g.tmp.ptr, g.aux.ptr
	modulate := func(index int) C.wm_op {
		// Metal requires both inputs bound even when normalization only reads x.
		op := C.wm_op{kind: C.IMAGE_MODULATE, groups: 1, out: norm, x: state, y: state, weight: g.mod.ptr,
			params: C.wm_params{width: C.uint(h), state: C.uint(index), eps: C.float(eps), xStep: C.uint(h), outStep: C.uint(h)}}
		if index%2 != 0 {
			op.out, op.y, op.params.yStep, op.groups = state, norm, C.uint(h), C.uint((h+31)/32)
		}
		return op
	}
	rotate := func(out, in buffer, gain deviceWeight, offset int) C.wm_op {
		return C.wm_op{kind: C.IMAGE_QK, groups: C.uint(heads), out: out, x: in, y: g.rot.ptr, weight: gain.ptr,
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
			imageProjection(tmp, norm, weights[0], h, h),
			imageProjection(aux, norm, weights[1], h, h),
			imageProjection(g.value.ptr, norm, weights[2], h, h),
			rotate(g.query.ptr, tmp, weights[7], 2*pre*h),
			rotate(aux, aux, weights[8], 0),
			{kind: C.IMAGE_ATTENTION, groups: C.uint((n + 3) / 4 * heads), out: tmp, x: g.query.ptr, y: aux, weight: g.value.ptr,
				params: C.wm_params{width: C.uint(d), slots: C.uint(heads), stride: C.uint(h), headsPerKV: 1,
					elements: C.uint(n), bidirectional: 1, window: C.uint(pre), state: C.uint(n + pre), queryScale: C.float(1 / math.Sqrt(float64(d)))}},
			imageProjection(norm, tmp, weights[3], h, h),
			modulate(1), modulate(2),
			imageProjection(tmp, norm, weights[4], h, m),
			imageProjection(aux, norm, weights[5], h, m),
			{kind: C.GATE, groups: C.uint((m + 31) / 32), out: tmp, x: tmp, y: aux,
				params: C.wm_params{width: C.uint(m), xStep: C.uint(m), yStep: C.uint(m), outStep: C.uint(m)}},
			imageProjection(norm, tmp, weights[6], m, h),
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

func (g *imageGPU) Convolve(dst, x, bias, gain []float32, weight checkpoint.Visual, width, height, in, out, size, step int) error {
	if size == 3 {
		if err := g.upload(&g.input, x); err != nil {
			return err
		}
		if len(gain) > 0 {
			if err := g.upload(&g.aux, gain); err != nil {
				return err
			}
			norm := C.wm_op{kind: C.IMAGE_NORM, groups: C.uint(width * height), out: g.input.ptr, x: g.input.ptr, y: g.aux.ptr, params: C.wm_params{width: C.uint(in)}}
			if err := g.run([]C.wm_op{norm}, nil, 1, 0); err != nil {
				return err
			}
		}
	} else if err := g.reserve(&g.input, 4*min(width*height, imageBatch)*in); err != nil {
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
	if err := g.reserve(&g.output, 4*min(imageBatch, rows)*out); err != nil {
		return err
	}
	for i := 0; i < rows; i += imageBatch {
		n := min(rows-i, imageBatch)
		var ops []C.wm_op
		src := g.input.ptr
		if size == 3 {
			if err := g.reserve(&g.tmp, 4*n*in*9); err != nil {
				return err
			}
			ops = append(ops, C.wm_op{kind: C.IMAGE_PATCH, groups: C.uint((in + 31) / 32), out: g.tmp.ptr, x: src,
				params: C.wm_params{width: C.uint(in), stride: C.uint(width), window: C.uint(height), state: C.uint(step), outStep: C.uint(in * 9)}})
			src = g.tmp.ptr
		} else {
			// Pointwise convolutions need only the current rows.
			if err := g.upload(&g.input, x[i*in:][:n*in]); err != nil {
				return err
			}
		}
		ops = append(ops, imageProjection(g.output.ptr, src, w, in*size*size, out),
			C.wm_op{kind: C.ADD, groups: C.uint((out + 31) / 32), out: g.output.ptr, x: g.output.ptr, y: g.aux.ptr,
				params: C.wm_params{width: C.uint(out), outStep: C.uint(out), xStep: C.uint(out)}})
		if err := g.run(ops, dst[i*out:][:n*out], n, i); err != nil {
			return err
		}
	}
	return nil
}
