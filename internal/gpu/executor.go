//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

/*
#cgo darwin,!kerneltest LDFLAGS: -framework Metal -framework MetalPerformanceShaders -framework Foundation
#cgo linux,cuda,!kerneltest LDFLAGS: ${SRCDIR}/../../.cache/libwingman_cuda.a -lcudart_static -lcuda -lstdc++ -ldl -lpthread -lrt
#include <stdlib.h>
#include "gpu.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"time"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels"
)

type buffer = unsafe.Pointer
type deviceWeight struct {
	ptr              buffer
	format, elements C.uint
	q4Group64        C.uint
}

type stateCopy struct {
	slot          int
	saved         buffer
	offset, bytes C.size_t
}

type kvStorage struct {
	slot, rowBytes int
}

const kvPageRows = 4096

// Executor owns the shared commands, weights and workspace for one program.
type Executor struct {
	*session
	bindings                 []historyBinding
	layout                   graph.HistoryLayout
	inkling, visionAttention bool
	allRows                  bool
	mutable                  map[*graph.Buffer]buffer
	draft                    *graph.Draft
	draftOps, verifyOps      []C.wm_op
	many                     []float32
	device                   buffer
	buffers                  []buffer
	kv                       []kvStorage
	kvLimit, pageSize        int
	commands                 []C.wm_op
	historyOps, minTail      int
	logits                   []float32
	group                    *decodeWorkspace
	sampleWork               buffer
	parallel                 bool
	cudaGraphs               bool
	graphReplays             int
	tableSource              graph.Table
	mapped                   []*checkpoint.Weight
	experts                  *expertCache
	expertStats              *ExpertCounters
	ple                      buffer
	lexical                  []float32
	tokens                   []C.int
	chunk                    int
	scoreHeads               int
	scoreWidth               int
	scoreSpace               int
	compactPitch             int
	fusedLimit               int
	profile                  bool
	ngramTime                time.Duration
}

func openNativeDevice() (buffer, error) {
	var source string
	if Backend == "metal" {
		var err error
		source, err = kernels.MetalSource()
		if err != nil {
			return nil, err
		}
	}
	src := C.CString(source)
	defer C.free(unsafe.Pointer(src))
	var msg [C.WM_ERROR_SIZE]C.char
	device := C.wm_open(src, &msg[0])
	if device == nil {
		return nil, errors.New(C.GoString(&msg[0]))
	}
	return device, nil
}

// New opens the selected backend and binds a single decoder program.
func New(p *graph.Program, opt Options) (graph.Executor, error) {
	c := p.Config
	if opt.Backend != Backend {
		return nil, fmt.Errorf("this build supports %s, requested %s", Backend, opt.Backend)
	}
	if v := os.Getenv("WINGMAN_CUDA_ATTENTION"); opt.Backend == "cuda" && opt.DraftTree && len(v) > 0 && v[0] == '0' {
		return nil, errors.New("draft tree requires CUDA attention kernels")
	}
	if uint64(opt.Context)*uint64(max(c.KVHeads*c.Dim, c.Heads)) > math.MaxUint32 {
		return nil, errors.New("context exceeds native GPU addressing limit")
	}
	device, err := openNativeDevice()
	if err != nil {
		return nil, err
	}
	b := &Executor{session: &session{}, device: device, logits: make([]float32, p.Steps[len(p.Steps)-1].Dst.N), inkling: c.Type == "inkling2_loop", visionAttention: p.VisionAttention}
	b.allRows = p.AllRows
	b.expertStats = &ExpertCounters{}
	b.cudaGraphs = opt.CUDAGraphs && opt.Backend == "cuda"
	b.parallel = opt.Parallel > 1
	if opt.PagedKV {
		b.pageSize = kvGranularity()
		if b.pageSize <= 0 {
			b.Close()
			return nil, errors.New("paged KV requires virtual memory support on this device")
		}
	}
	if err := b.bindProgram(p, opt); err != nil {
		b.Close()
		return nil, err
	}
	switch c.Type {
	case "qwen4_moe", "gemma4", "muse_glimmer", "mistral5_nano", "inkling2_loop":
		if len(b.logits) == c.Vocab && (p.Draft == nil || c.Type == "qwen4_moe") {
			b.group = &decodeWorkspace{limit: opt.Context}
			b.session.owner = b.group
		}
	}
	if opt.GPUSampling {
		b.sampleWork = C.wm_buffer(device, nil, C.wm_sampling_bytes(C.size_t(len(b.logits))))
		if b.sampleWork == nil {
			b.Close()
			return nil, errors.New("cannot allocate GPU sampling workspace")
		}
		b.buffers = append(b.buffers, b.sampleWork)
	}
	return b, nil
}

func (b *Executor) Close() {
	b.group = nil
	if b.tableSource != nil {
		b.tableSource.Close()
	}
	b.session.Close()
	for _, p := range b.buffers {
		C.wm_release(p)
	}
	C.wm_close(b.device)
	for _, w := range b.mapped {
		w.Close()
	}
	if b.experts != nil {
		b.experts.nvFiles.Close()
	}
	b.experts = nil
}

// GraphReplays counts reuses of an existing single-token CUDA graph.
func (b *Executor) GraphReplays() int { return b.graphReplays }

func (b *Executor) SetVector(v *graph.Buffer, x []float32) error {
	ptr := b.mutable[v]
	if ptr == nil || !v.Vector || len(x) != v.N || len(x) == 0 {
		return errors.New("invalid mutable vector")
	}
	if C.wm_write(b.device, ptr, unsafe.Pointer(&x[0]), C.size_t(4*len(x))) != 0 {
		return errors.New("normalization gain upload failed")
	}
	return nil
}

func (b *Executor) Forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	b.rewindDraft(max(0, pos-1))
	if b.allRows && len(ids) > 1 {
		// The native executor reads the final buffer of each submission.
		// Preserve every batch, including chunks split by score workspace.
		width := len(b.logits)
		rows := make([]float32, len(ids)*width)
		for i := 0; i < len(ids); {
			n := b.batchSize(pos+i, len(ids)-i, true)
			if _, err := b.execute(ctx, b.commands, ids[i:i+n], pos+i, rows[i*width:][:n*width], true); err != nil {
				return nil, err
			}
			i += n
		}
		return rows, nil
	}
	return b.execute(ctx, b.commands, ids, pos, b.logits, true)
}

func (b *Executor) PrefillBatchSize() int { return b.chunk }

func (b *Executor) Prefill(ctx context.Context, ids []int, pos, tail int) error {
	b.rewindDraft(max(0, pos-1))
	commands := b.commands
	// A short tail may still depend on assistant-only sliding history.
	if b.historyOps > 0 && tail >= b.minTail {
		commands = commands[:b.historyOps]
	}
	_, err := b.execute(ctx, commands, ids, pos, nil, true)
	return err
}

func (b *Executor) execute(ctx context.Context, commands []C.wm_op, ids []int, pos int, scores []float32, target bool) ([]float32, error) {
	return b.dispatch(ctx, commands, ids, pos, scores, target, nil)
}

func (b *Executor) dispatch(ctx context.Context, commands []C.wm_op, ids []int, pos int, scores []float32, target bool, pick *C.wm_sampling) ([]float32, error) {
	var msg [C.WM_ERROR_SIZE]C.char
	if target && pos < b.sharedRows {
		if err := b.PrepareKV(pos); err != nil {
			return nil, err
		}
	}
	if err := b.growKV(ctx, pos+len(ids)); err != nil {
		return nil, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	width := len(b.lexical) / len(b.tokens)
	var reads chan error
	// Only the main program was checked for compact attention. Verification
	// and the predictor use separate command lists and ordinary strides.
	prompt := target && commands[0].params.verify == 0
	n := b.batchSize(pos, len(ids), prompt)
	if target && b.table != nil && len(ids) > n {
		reads = make(chan error, 1)
	}
	for i := 0; i < len(ids); {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for j, id := range ids[i : i+n] {
			b.tokens[j] = C.int(id)
		}
		ops := commands
		if prompt && b.historyOps > 0 && len(ids)-i-n >= b.minTail {
			ops = ops[:b.historyOps]
		}
		if prompt && b.mediaRows[pos+i] != nil {
			// Replace the lookup while keeping the actual placeholder IDs
			// for Qwen's n-gram history. Every residual stream starts alike.
			first := commands[0]
			rows := make([]float32, 0, n*int(first.groups)*int(first.params.width))
			for j := range n {
				for range int(first.groups) {
					rows = append(rows, b.mediaRows[pos+i+j]...)
				}
			}
			if C.wm_write(b.device, first.out, unsafe.Pointer(&rows[0]), C.size_t(4*len(rows))) != 0 {
				return nil, errors.New("vision embedding upload failed")
			}
			ops = ops[1:]
			if b.inkling {
				ops = ops[1:]
			}
			if b.visionAttention {
				ops = gemmaMediaOps(ops)
			}
		}
		if target && b.table != nil {
			if i == 0 {
				var start time.Time
				if b.profile {
					start = time.Now()
				}
				if err := b.table.Fetch(b.lexical[:n*width], ids[:n], pos); err != nil {
					return nil, err
				}
				if b.profile {
					b.ngramTime += time.Since(start)
				}
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if C.wm_write(b.device, b.ple, unsafe.Pointer(&b.lexical[0]), C.size_t(4*n*width)) != 0 {
				return nil, errors.New("n-gram upload failed")
			}
		}
		var out *C.float
		if i+n == len(ids) && len(scores) > 0 {
			out = (*C.float)(&scores[0])
		}
		// wm_write copied this chunk into device storage. The disk reader
		// can now fill the same host buffer while the GPU processes it.
		first := i + n
		nextSize := b.batchSize(pos+first, len(ids)-first, prompt)
		prefetch := reads != nil && nextSize > 0
		if prefetch {
			next := ids[first : first+nextSize]
			go func() { reads <- b.table.Fetch(b.lexical[:len(next)*width], next, pos+first) }()
		}
		var rc, replay C.int
		if b.cudaGraphs && prompt && len(ids) == 1 && out != nil && len(b.mediaRows) == 0 && len(ops) == len(b.commands) {
			replay = 1
		}
		var stageErr error
		if b.experts != nil {
			ops, stageErr = b.stageExperts(ctx, ops, pos+i, n, target, &msg[0])
		}
		if stageErr == nil && (pick != nil || replay != 0) {
			work := b.sampleWork
			// Only a presence penalty carries sampler state across turns.
			// Leave the ordinary greedy and temperature scratch shared.
			if b.parallel && pick != nil && pick.penalty != 0 {
				if b.presence.ptr == nil {
					n := C.wm_sampling_bytes(C.size_t(len(b.logits)))
					ptr := C.wm_buffer(b.device, nil, n)
					if ptr == nil {
						return nil, errors.New("cannot allocate GPU sampling history")
					}
					b.presence = deviceBuffer{ptr: ptr, bytes: int(n)}
				}
				work = b.presence.ptr
			}
			rc = C.wm_decode(b.device, &ops[0], C.int(len(ops)), &b.tokens[0], C.int(pos), out, C.size_t(len(scores)*4), pick, work, replay, &msg[0])
			if rc == 1 {
				b.graphReplays++
				rc = 0
			}
		} else if stageErr == nil {
			rc = C.wm_run(b.device, &ops[0], C.int(len(ops)), &b.tokens[0], C.int(n), C.int(pos+i), out, C.size_t(len(scores)*4), &msg[0])
		}
		// Join even on cancellation or a GPU error. The next request
		// and Close must have exclusive access to the table's history.
		if prefetch {
			var start time.Time
			if b.profile {
				start = time.Now()
			}
			err := <-reads
			if b.profile {
				b.ngramTime += time.Since(start)
			}
			if err != nil {
				return nil, err
			}
		}
		if stageErr != nil {
			return nil, stageErr
		}
		if rc != 0 {
			return nil, errors.New(C.GoString(&msg[0]))
		}
		i, n = first, nextSize
	}
	return scores, nil
}
