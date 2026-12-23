//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

type expertCache struct {
	layers  []expertLayer
	target  int // target routes precede any MTP routes
	choices []float32
}

type expertLayer struct {
	up, down expertMatrix
	slots    *expertSlots
}

type expertMatrix struct {
	host   *checkpoint.Weight
	device buffer
}

func (b *Executor) ExpertCache() *ExpertCounters { return b.expertStats }

// Route IDs address rows in one gate/up buffer and one down buffer. Give
// each bank the original layer shape so even a dense prefill can use the
// normal grouped kernels. Distribute layers evenly between the banks.
func (b *Executor) bindExperts(p *graph.Program, opt Options, batch int) (map[*graph.Buffer]*expertMatrix, error) {
	if opt.ExpertCacheBytes == 0 {
		return nil, nil
	}
	var layers [][2]*graph.Buffer
	var sizes [2]int64
	var experts, top, target int
	collect := func(steps []graph.Step) error {
		for i, route := range steps {
			if route.Kind != "route" {
				continue
			}
			next := i + 1
			if next < len(steps) && steps[next].Kind == "rms" {
				next++ // Gemma normalizes after the router.
			}
			if next+1 >= len(steps) || steps[next].Kind != "expert_in" || steps[next+1].Kind != "expert_out" ||
				steps[next].Y != route.Dst || steps[next+1].Y != route.Dst || route.Width < 1 || route.Stride < 1 {
				return errors.New("unsupported routed expert operations")
			}
			layer := [2]*graph.Buffer{steps[next].W, steps[next+1].W}
			for j, v := range layer {
				if v == nil || !v.Expert || v.Packed != nil || len(v.Tensor.Shape) != 3 || v.Tensor.Shape[0] != route.Width {
					return errors.New("unsupported routed expert matrix")
				}
				size := opt.Tensor(v).Bytes(v.Bits(opt.Bits, opt.ExpertBits))
				if size < 1 || size%int64(route.Width) != 0 || len(layers) > 0 && (sizes[j] != size || experts != route.Width) {
					return errors.New("expert cache requires uniform routed expert layers")
				}
				sizes[j] = size
			}
			experts, top = route.Width, max(top, route.Stride)
			layers = append(layers, layer)
		}
		return nil
	}
	if err := collect(p.Steps); err != nil {
		return nil, err
	}
	target = len(layers)
	if p.Draft != nil {
		if err := collect(p.Draft.Steps); err != nil {
			return nil, err
		}
	}
	if len(layers) == 0 {
		return nil, errors.New("expert cache requires routed expert weights")
	}
	size := sizes[0] + sizes[1]
	if opt.ExpertCacheBytes < size {
		return nil, fmt.Errorf("expert cache requires at least %d bytes (%d MiB) to fit one routed layer", size, (size+(1<<20)-1)>>20)
	}
	banks := int(opt.ExpertCacheBytes / size)
	if banks >= len(layers) {
		return nil, nil // Fully resident, including CUDA graph replay.
	}
	c := &expertCache{layers: make([]expertLayer, len(layers)), target: target, choices: make([]float32, 2*top*batch)}
	lookup := make(map[*graph.Buffer]*expertMatrix, 2*len(layers))
	for i, pair := range layers {
		l := &c.layers[i]
		if i < banks {
			slots := newExpertSlots(experts)
			l.slots = &slots
			for j, matrix := range []*expertMatrix{&l.up, &l.down} {
				ptr := C.wm_buffer(b.device, nil, C.size_t(sizes[j]))
				if ptr == nil {
					return nil, fmt.Errorf("cannot allocate %d bytes for routed expert cache", sizes[j])
				}
				b.buffers = append(b.buffers, ptr)
				matrix.device = ptr
				b.expertStats.stats.DeviceBytes += sizes[j]
			}
		} else {
			bank := &c.layers[i%banks]
			l.slots, l.up.device, l.down.device = bank.slots, bank.up.device, bank.down.device
		}
		lookup[pair[0]], lookup[pair[1]] = &l.up, &l.down
	}
	b.experts = c
	b.cudaGraphs = false // routing depends on the current batch
	return lookup, nil
}

func (m *expertMatrix) upload(device buffer, slots *expertSlots) error {
	data := m.host.Data
	n := len(slots.entries)
	if len(slots.pending) == 1 && slots.pending[0].count == n {
		if C.wm_write(device, m.device, unsafe.Pointer(&data[0]), C.size_t(len(data))) != 0 {
			return errors.New("expert bank upload failed")
		}
		return nil
	}
	start := 0
	for _, width := range expertPlanes(m.host, n) {
		if width == 0 {
			break
		}
		for _, span := range slots.pending {
			src, dst := start+width*span.src, start+width*span.dst
			if C.wm_transfer(device, m.device, C.size_t(dst), unsafe.Pointer(&data[src]), C.size_t(width*span.count), 1) != 0 {
				return errors.New("expert upload failed")
			}
		}
		start += width * n
	}
	return nil
}

// Stop immediately after each router and download just its selected IDs
// and probabilities. After staging the misses, the next segment can run
// the original expert projections on the translated IDs. The final
// segment retains the normal logits, device sampling and verification paths.
func (b *Executor) stageExperts(ctx context.Context, ops []C.wm_op, pos, n int, target bool, msg *C.char) ([]C.wm_op, error) {
	c := b.experts
	layer, start := 0, 0
	if !target {
		layer = c.target
	}
	for i := range ops {
		op := &ops[i]
		if op.kind != C.EXPERTS_ROUTE {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		l := &c.layers[layer]
		choices := c.choices[:2*n*int(op.params.stride)]
		bytes := C.size_t(len(choices) * 4)
		if C.wm_run(b.device, &ops[start], C.int(i+1-start), &b.tokens[0], C.int(n), C.int(pos), (*C.float)(&choices[0]), bytes, msg) != 0 {
			return nil, errors.New(C.GoString(msg))
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		hits, misses, changed, err := l.slots.route(layer, choices)
		if err != nil {
			return nil, err
		}
		if misses > 0 {
			for _, matrix := range []*expertMatrix{&l.up, &l.down} {
				if err := matrix.upload(b.device, l.slots); err != nil {
					clear(l.slots.entries) // neither half of a partial fill can be reused
					return nil, err
				}
			}
		}
		unit := (len(l.up.host.Data) + len(l.down.host.Data)) / len(l.slots.entries)
		b.expertStats.record(hits, misses, unit*misses)
		if changed && C.wm_write(b.device, op.out, unsafe.Pointer(&choices[0]), bytes) != 0 {
			return nil, errors.New("expert route upload failed")
		}
		layer++
		start = i + 1
	}
	return ops[start:], nil
}
