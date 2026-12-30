//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"fmt"
	"os"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// Bound scratch space for streamed projections and decoder patches.
const deviceBatch = 1024

type deviceBuffer struct {
	ptr   buffer
	bytes int
}

func (b *deviceBuffer) release() {
	if b.ptr != nil {
		C.wm_release(b.ptr)
		*b = deviceBuffer{}
	}
}

type weightKey struct {
	path   string
	offset int64
	count  int
	folded bool // normalized, reordered weights for causal convolution
}

// Device streams projections and holds cached weights for an encoder or diffusion model.
type Device struct {
	ctx                     context.Context
	device                  buffer
	owned                   bool
	input, output, tmp, aux deviceBuffer
	weights                 [9]deviceBuffer
	mod, rot, query, value  deviceBuffer
	prefix                  []float32
	cache                   map[weightKey]deviceWeight
	bits                    int
	packing                 deviceBuffer
	budget                  int64
	raw                     []byte
	expanded                []float32
}

// NewImageDevice opens a device for image generation.
func NewImageDevice(ctx context.Context, backend string, bits int) (qwenimage.Device, error) {
	if backend != Backend {
		return nil, fmt.Errorf("this build supports %s image generation, requested %s", Backend, backend)
	}
	device, err := openNativeDevice()
	if err != nil {
		return nil, err
	}
	return &Device{ctx: ctx, device: device, owned: true, bits: bits}, nil
}

// NewEncoderDevice opens a device with weight reuse across encoder requests.
func NewEncoderDevice(backend string) (graph.EncoderDevice, error) {
	if backend != Backend {
		return nil, fmt.Errorf("this build supports %s, requested %s", Backend, backend)
	}
	device, err := openNativeDevice()
	if err != nil {
		return nil, err
	}
	g := &Device{ctx: context.Background(), device: device, owned: true}
	g.CacheWeights(true)
	return g, nil
}

func (g *Device) SetContext(ctx context.Context) { g.ctx = ctx }

// A prompt's image encoder borrows the language model device while the
// engine slot is held. Its scratch is freed before text prefill.
func (b *Executor) VisionDevice(ctx context.Context) vision.Device {
	return &Device{ctx: ctx, device: b.device}
}

func (g *Device) Close() {
	g.CacheWeights(false)
	g.input.release()
	g.output.release()
	g.tmp.release()
	g.aux.release()
	if g.owned {
		C.wm_close(g.device)
	}
}

func (g *Device) CacheWeights(on bool) {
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
		g.cache = make(map[weightKey]deviceWeight)
		g.budget = int64(C.wm_image_budget(g.device))
	}
}

func (g *Device) reserve(b *deviceBuffer, bytes int) error {
	if err := g.ctx.Err(); err != nil {
		return err
	}
	if b.bytes >= bytes {
		return nil
	}
	b.release()
	b.ptr = C.wm_buffer(g.device, nil, C.size_t(bytes))
	if b.ptr == nil {
		return fmt.Errorf("%s image buffer allocation failed (%d bytes)", Backend, bytes)
	}
	b.bytes = bytes
	return nil
}

// Upload a quantized matrix in the smallest format that keeps its values.
// The matrix kernels are much slower with FP32 weights.
func (g *Device) quantized(w *deviceWeight, b *deviceBuffer, p checkpoint.Visual, cols, height, width int) error {
	count := height * width
	var data []byte
	switch {
	case p.NVFP4() && count == p.Count:
		w.format = C.WM_NVFP4
		data = g.staging(p.Bytes())
		if err := p.Load(data); err != nil {
			return err
		}
	case p.Rounded():
		w.format = 1
		buf := g.staging(2*count + p.Bytes())
		data = buf[:2*count]
		if err := p.ReadBF16(data, buf[2*count:]); err != nil {
			return err
		}
		clear(data[2*p.Count:])
		widen(data[:2*p.Count/cols*width], 2*cols, 2*width)
	default:
		if cap(g.expanded) < count {
			g.expanded = make([]float32, count)
		}
		x := g.expanded[:count]
		if err := p.Read(x, g.staging(p.Bytes())); err != nil {
			return err
		}
		clear(x[p.Count:])
		widen(x[:p.Count/cols*width], cols, width)
		if err := g.upload(b, x); err != nil {
			return err
		}
		w.ptr = b.ptr
		return nil
	}
	if err := g.reserve(b, len(data)); err != nil {
		return err
	}
	if C.wm_write(g.device, b.ptr, unsafe.Pointer(&data[0]), C.size_t(len(data))) != 0 {
		return fmt.Errorf("%s image weight upload failed", Backend)
	}
	w.ptr = b.ptr
	return nil
}

func (g *Device) upload(b *deviceBuffer, x []float32) error {
	if err := g.reserve(b, len(x)*4); err != nil {
		return err
	}
	if C.wm_write(g.device, b.ptr, unsafe.Pointer(&x[0]), C.size_t(len(x)*4)) != 0 {
		return fmt.Errorf("%s image upload failed", Backend)
	}
	return nil
}

func (g *Device) staging(n int) []byte {
	if cap(g.raw) < n {
		g.raw = make([]byte, n)
	}
	return g.raw[:n]
}

// Stream single-use matrices in source precision. On unified memory read
// straight into a shared Metal buffer. Reserve the cache only for repeated
// weights and stream the excess through the same scratch slots.
func (g *Device) matrix(slot int, p checkpoint.Visual) (deviceWeight, error) {
	return g.padded(slot, p, p.Count, 1, p.Count)
}

// Move matrix rows apart in place, starting with the last one.
func widen[T byte | float32](data []T, cols, width int) {
	rows := len(data) / width
	if cols == width {
		return
	}
	for r := rows - 1; r >= 0; r-- {
		copy(data[r*width:], data[r*cols:][:cols])
		clear(data[r*width+cols:][:width-cols])
	}
}

// Extend a matrix with zeros to height x width.
func (g *Device) padded(slot int, p checkpoint.Visual, cols, height, width int) (deviceWeight, error) {
	var w deviceWeight
	t, raw := p.FloatTensor()
	b := &g.weights[slot]
	count := height * width
	w.elements = C.uint(count)
	if !raw {
		err := g.quantized(&w, b, p, cols, height, width)
		return w, err
	}
	switch t.DType {
	case "BF16":
		w.format = 1
	case "F16":
		w.format = 2
	}
	key := weightKey{path: t.File, offset: t.Offset, count: count}
	if cached, ok := g.cache[key]; ok {
		return cached, nil
	}
	// Jina caches source matrices. Only the diffusion transformer enables
	// packing, which skips small input and output projections.
	pack := g.cache != nil && count == p.Count && len(t.Shape) == 2 && min(t.Shape[0], t.Shape[1]) >= 256 && t.Packed(g.bits) && !t.Q4Group64
	if pack {
		b = &g.packing
	}
	element := int(t.Size) / p.Count
	size := count * element
	if err := g.reserve(b, size); err != nil {
		return w, err
	}
	w.ptr = b.ptr
	ptr := C.wm_contents(w.ptr)
	var data []byte
	if ptr != nil {
		data = unsafe.Slice((*byte)(ptr), size)
	} else {
		data = g.staging(size)
	}
	f, err := os.Open(t.File)
	if err != nil {
		return w, err
	}
	_, err = f.ReadAt(data[:t.Size], t.Offset)
	f.Close()
	if err != nil {
		return w, err
	}
	clear(data[t.Size:])
	widen(data[:p.Count/cols*width*element], cols*element, width*element)
	if ptr == nil && C.wm_write(g.device, w.ptr, unsafe.Pointer(&data[0]), C.size_t(size)) != 0 {
		return w, fmt.Errorf("%s image weight upload failed", Backend)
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
		op := C.wm_op{kind: C.PROJECTION_PACK, groups: C.uint(p.Count / group), out: b.ptr, weight: w.ptr,
			params: C.wm_params{format: w.format, elements: w.elements, width: C.uint(g.bits)}}
		if err := g.run([]C.wm_op{op}, nil, 1, 0); err != nil {
			return w, err
		}
		w.ptr, w.format = b.ptr, C.uint(g.bits)
	}
	if int64(b.bytes) <= g.budget && g.cache != nil {
		g.cache[key] = w
		g.budget -= int64(b.bytes)
		*b = deviceBuffer{}
	}
	return w, nil
}

func (g *Device) run(ops []C.wm_op, dst []float32, rows, pos int) error {
	if err := g.ctx.Err(); err != nil {
		return err
	}
	var msg [C.WM_ERROR_SIZE]C.char
	if C.wm_run(g.device, &ops[0], C.int(len(ops)), nil, C.int(rows), C.int(pos), (*C.float)(unsafe.SliceData(dst)), C.size_t(4*len(dst)), &msg[0]) != 0 {
		return errors.New(C.GoString(&msg[0]))
	}
	return nil
}

func (g *Device) batches(dst, x []float32, in, out int, ops []C.wm_op) error {
	rows := len(x) / in
	for i := 0; i < rows; i += deviceBatch {
		n := min(rows-i, deviceBatch)
		if err := g.upload(&g.input, x[i*in:][:n*in]); err != nil {
			return err
		}
		if err := g.run(ops, dst[i*out:][:n*out], n, i); err != nil {
			return err
		}
	}
	return nil
}

func (g *Device) prepare(rows, in, out int) error {
	rows = min(rows, deviceBatch)
	if err := g.reserve(&g.input, 4*rows*in); err != nil {
		return err
	}
	return g.reserve(&g.output, 4*rows*out)
}
