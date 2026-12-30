//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

// Make changes to the native operation list invalidate the cgo build cache.
//
//go:embed ops.def
var _ string

// Graph steps and directly submitted operations share the same native IDs.
// Read the graph names once, before binding the first program.
var graphKernels = func() map[string]C.wm_kernel {
	kinds := make(map[string]C.wm_kernel, C.KERNEL_COUNT)
	for i := 0; i < int(C.KERNEL_COUNT); i++ {
		kind := C.wm_kernel(i)
		step := C.GoString(C.wm_graph_step(kind))
		if step == "" {
			continue
		}
		if _, ok := kinds[step]; ok {
			panic("duplicate graph step " + step)
		}
		kinds[step] = kind
	}
	return kinds
}()

func (b *Executor) bindProgram(p *graph.Program, opt Options) error {
	// Softmax reuses the score rows in place. Bound this one workspace
	// independent of the KV cache and of the number of layers.
	key := "WINGMAN_METAL_BATCH"
	batch, maxBatch, workspace := 512, 1024, 48<<20
	if Backend == "cuda" {
		key = "WINGMAN_CUDA_BATCH"
		maxBatch = C.WM_CUDA_MAX_BATCH
		batch, workspace = maxBatch, 528<<20
	}
	if p.Config.Type == "inkling2_loop" {
		if Backend == "cuda" {
			batch, maxBatch, workspace = inkling.MaxBatch, inkling.MaxBatch, 192<<20
		} else {
			batch, maxBatch, workspace = 512, 512, 64<<20
		}
	}
	if p.Config.Type == "gemma4" {
		batch, maxBatch, workspace = gemma.MaxBatch, gemma.MaxBatch, 64<<20
	}
	if p.Config.Type == "muse_glimmer" {
		// Match the spare slots in the target and assistant KV rings.
		batch, maxBatch, workspace = muse.MaxBatch, muse.MaxBatch, 64<<20
		if Backend == "cuda" && p.Slots == opt.Context {
			maxBatch = muse.CUDABatch
		}
	}
	if p.Config.PromptBatch > 0 {
		batch = p.Config.PromptBatch
	} else {
		var err error
		batch, err = ConfiguredBatch(key, batch, maxBatch)
		if err != nil {
			return err
		}
	}
	b.chunk = min(batch, opt.Context)
	scores := b.planAttention(p.Steps, workspace)
	batch = b.chunk
	if b.visionAttention {
		// A smaller configured text batch must not split an image.
		batch = max(batch, min(opt.Context, 280))
	}
	b.draft = p.Draft
	block := 0
	var draftOnly map[*graph.Buffer]bool
	if b.draft != nil {
		block = min(b.draft.Block, opt.Context)
		if opt.DraftTokens > 0 {
			block = min(block, opt.DraftTokens+1)
		}
		// Unlike prompt processing, verification cannot split a block
		// across calls. At 256K a 16-row Muse tree needs 512 MiB of
		// scores. Reserve only what the requested width requires.
		if p.Config.Type == "muse_glimmer" {
			b.scoreSpace = max(b.scoreSpace, block*b.scoreWidth)
		}
		if b.batchSize(opt.Context-block, block, false) < block {
			return fmt.Errorf("speculation requires a GPU batch of at least %d tokens", block)
		}
		b.many = make([]float32, block*p.Config.Vocab)
		if b.draft.Cache == 0 {
			// A masked block only runs for the anchor and its guesses.
			// Reserve full prompt batches for shared buffers such as K/V
			// injection scratch, never for the assistant vocabulary rows.
			draftOnly = make(map[*graph.Buffer]bool)
			for _, op := range b.draft.Steps {
				draftOnly[op.Dst] = true
			}
			for _, op := range p.Steps {
				delete(draftOnly, op.Dst)
			}
		}
	}
	b.tokens = make([]C.int, batch)
	offload, err := b.bindExperts(p, opt, batch)
	if err != nil {
		return err
	}
	step := p.Pitches()
	b.historyOps, b.minTail = p.PrefillPrefix(step)
	views := p.RecurrentViews(batch)
	// Plan temporary rows before allocating device memory. Histories,
	// lexical uploads and the vocabulary output have separate lifetimes.
	temporary := make(map[*graph.Buffer]int)
	for _, v := range p.Buffers {
		if v.Name != "" || v.Packed != nil || step[v] == 0 || views[v].Storage != nil {
			continue
		}
		rows := batch
		if draftOnly[v] {
			rows = block
		}
		size := v.N + (rows-1)*step[v]
		if scores[v] {
			size = min(size, b.scoreSpace)
		}
		temporary[v] = size
	}
	slots := p.ScratchSlots(temporary)
	scratch := make(map[*graph.Buffer]buffer)
	storage := make(map[*graph.RecurrentStorage]buffer)
	verifyRows := max(1, block)
	if p.Lexical != nil {
		b.tableSource = p.Table
		if err := b.tableSource.Open(); err != nil {
			return err
		}
		b.table = b.tableSource.NewSession()
	}
	var upload []byte
	weights := prefetchWeights(p.Buffers, opt.WeightOptions)
	weights.hostExperts = b.experts != nil
	defer weights.close()
	bound := map[*graph.Buffer]deviceWeight{}
	formats := map[string]int{
		"BF16": 1, "F16": 2, checkpoint.FractionalType: C.WM_FRACTIONAL,
		checkpoint.MXFP4Type: C.WM_MXFP4, checkpoint.MXFP8Type: C.WM_MXFP8,
		checkpoint.NVFP4Type: C.WM_NVFP4, checkpoint.ExpertNVFP4Type: C.WM_EXPERT_NVFP4,
		checkpoint.RoutedNVFP4Type: C.WM_ROUTED_NVFP4,
	}
	for _, v := range p.Buffers {
		if block := views[v].Storage; block != nil {
			ptr := storage[block]
			if ptr == nil {
				n := block.Rows + block.History
				if opt.MTP {
					// Keep the state after each possible accepted prefix
					// of a verification, separately from the prompt checkpoint.
					n += (verifyRows - 1) * block.History
				}
				if n > math.MaxUint32 {
					return errors.New("recurrent storage exceeds GPU addressing limit")
				}
				ptr = C.wm_buffer(b.device, nil, C.size_t(4*n))
				if ptr == nil {
					return fmt.Errorf("cannot allocate %d bytes of recurrent storage", 4*n)
				}
				storage[block] = ptr
				slot := b.addHistory(ptr, 4*n)
				b.snapshots = append(b.snapshots, stateCopy{slot: slot, offset: C.size_t(4 * block.Rows), bytes: C.size_t(4 * block.History)})
			}
			bound[v] = deviceWeight{ptr: ptr}
			continue
		}
		if bank, ok := v.Packed.(*checkpoint.RoutedNVFP4); ok {
			size := int64(bank.Size())
			b.expertStats.stats.WeightBytes += size
			if matrix := offload[v]; matrix != nil {
				w, err := bank.Map(b.experts.nvFiles)
				if err != nil {
					return fmt.Errorf("%s: %w", v.Name, err)
				}
				matrix.host = w
				bound[v] = deviceWeight{ptr: matrix.device, format: C.WM_ROUTED_NVFP4, elements: C.uint(v.N)}
				continue
			}
			b.expertStats.stats.DeviceBytes += size
		}
		if v.Packed != nil && Backend == "metal" {
			size := v.Packed.Size()
			ptr := C.wm_buffer(b.device, nil, C.size_t(size))
			if ptr == nil {
				return fmt.Errorf("cannot allocate %d bytes on GPU for %s", size, v.Name)
			}
			b.buffers = append(b.buffers, ptr)
			dst := unsafe.Slice((*byte)(C.wm_contents(ptr)), size)
			if err := v.Packed.LoadInto(dst); err != nil {
				return fmt.Errorf("%s: %w", v.Name, err)
			}
			bound[v] = deviceWeight{ptr: ptr, format: C.uint(formats[v.Packed.Format()]), elements: C.uint(v.N)}
			continue
		}
		size := v.N
		if n, ok := temporary[v]; ok {
			size = n
			if slot := slots[v]; slot != nil {
				if ptr := scratch[slot]; ptr != nil {
					// Reuse storage but retain this buffer's logical shape.
					bound[v] = deviceWeight{ptr: ptr, elements: C.uint(v.N)}
					continue
				}
				size = temporary[slot]
			}
		}
		if b.draft != nil && v == p.Steps[len(p.Steps)-1].Dst {
			size = len(b.many)
		}
		if v.Name == "" && size > math.MaxUint32 {
			return errors.New("batched activation exceeds GPU addressing limit")
		}
		size *= 4
		if v.KVRows > 0 && (v.KVRows != opt.Context || size%v.KVRows != 0 || !p.IsHistory(v, step[v])) {
			return errors.New("invalid linear KV layout")
		}
		if b.pageSize > 0 {
			if v.KVRows > 0 && size > b.pageSize {
				ptr, err := b.bindPages(size, opt.Context)
				if err != nil {
					return err
				}
				bound[v] = deviceWeight{ptr: ptr, elements: C.uint(v.N)}
				continue
			}
		} else if Backend == "metal" && v.KVRows > kvPageRows {
			b.kvRows, b.kvLimit = kvPageRows, v.KVRows
			rowBytes := size / v.KVRows
			b.kv = append(b.kv, kvStorage{slot: len(b.history), rowBytes: rowBytes})
			size = b.kvRows * rowBytes
		}
		var data unsafe.Pointer
		format := 0
		var q4Group64 C.uint
		var mapped *checkpoint.Weight
		if v.Packed != nil {
			// Metal fills its buffers directly above. CUDA and the scalar
			// backend finish copying before wm_buffer returns, so one host
			// buffer is enough for every packed matrix and expert bank.
			size = v.Packed.Size()
			if len(upload) < size {
				upload = make([]byte, size)
			}
			if err := v.Packed.LoadInto(upload[:size]); err != nil {
				return fmt.Errorf("%s: %w", v.Name, err)
			}
			data = unsafe.Pointer(&upload[0])
			format = formats[v.Packed.Format()]
		} else if v.Name != "" {
			w, vec, err := weights.load(v)
			if err != nil {
				return err
			}
			if w == nil {
				data = unsafe.Pointer(&vec[0])
			} else {
				data = unsafe.Pointer(&w.Data[0])
				size = len(w.Data)
				if w.Mapped() {
					mapped = w
				}
				format = formats[w.DType]
				if w.Bits != 0 {
					format = w.Bits
				}
				if w.Q4Group64 {
					q4Group64 = 1
				}
				if v.Expert {
					b.expertStats.stats.WeightBytes += int64(size)
					if matrix := offload[v]; matrix != nil {
						matrix.host = w
						if mapped != nil {
							b.mapped = append(b.mapped, mapped)
						}
						bound[v] = deviceWeight{ptr: matrix.device, format: C.uint(format), elements: C.uint(v.N), q4Group64: q4Group64}
						continue
					}
					b.expertStats.stats.DeviceBytes += int64(size)
				}
			}
		}
		var ptr buffer
		if mapped != nil {
			ptr = C.wm_mapped(b.device, data, C.size_t(size))
			if ptr != nil {
				b.mapped = append(b.mapped, mapped)
			}
		}
		if ptr == nil {
			ptr = C.wm_buffer(b.device, data, C.size_t(size))
			if mapped != nil {
				mapped.Close()
			}
		}
		if ptr == nil {
			return fmt.Errorf("cannot allocate %d bytes on GPU for %s", size, v.Name)
		}
		if v.Mutable {
			if b.mutable == nil {
				b.mutable = make(map[*graph.Buffer]buffer)
			}
			b.mutable[v] = ptr
		}
		if slot := slots[v]; slot != nil {
			scratch[slot] = ptr
		}
		if p.IsHistory(v, step[v]) {
			b.addHistory(ptr, size)
		} else {
			b.buffers = append(b.buffers, ptr)
		}
		bound[v] = deviceWeight{ptr: ptr, format: C.uint(format), elements: C.uint(v.N), q4Group64: q4Group64}
	}
	if p.Lexical != nil {
		b.ple = bound[p.Lexical].ptr
		b.lexical = make([]float32, batch*p.Lexical.N)
		bound[nil] = bound[p.Lexical]
	} else {
		bound[nil] = bound[p.Buffers[0]]
	}
	steps := p.Steps
	if b.draft != nil {
		steps = append(steps[:len(steps):len(steps)], b.draft.Steps...)
	}
	for index, op := range steps {
		kind, ok := graphKernels[op.Kind]
		if !ok {
			return fmt.Errorf("unknown kernel %s", op.Kind)
		}
		w := bound[op.W]
		params := C.wm_params{width: C.uint(op.Width), stride: C.uint(op.Stride), headsPerKV: C.uint(op.Aux), eps: C.float(p.Config.Epsilon), theta: C.float(p.Config.Theta), elements: w.elements, format: w.format}
		if op.Bidirectional {
			params.bidirectional = 1
		}
		params.q4Group64 = w.q4Group64
		params.iteration = C.uint(op.Iteration)
		params.window = C.uint(op.Window)
		params.slots = C.uint(op.Slots)
		params.kvBits = C.uint(op.KVBits)
		if kind == C.ATTENTION_SCORE {
			// The CUDA FP16 option applies to packed dense layers.
			// Keep source-precision runs as the reference.
			params.format = C.uint(opt.Bits)
		}
		if kind == C.PROJECTION_DENSE {
			params.kvBits = C.uint(opt.KVBits)
			params.streams = C.uint(op.Aux)
			if nv, ok := op.W.Packed.(*checkpoint.NVFP4); ok && nv.Calibrated() {
				params.calibrated = 1
			}
		}
		if op.Epsilon != 0 {
			params.eps = C.float(op.Epsilon)
		}
		if op.Theta != 0 {
			params.theta = C.float(op.Theta)
		}
		if op.GELU {
			params.gelu = 1
		}
		if op.QueryScale != 0 {
			params.queryScale = C.float(op.QueryScale)
		}
		if op.Indirect {
			params.indexed = C.WM_SELECTED_KEYS
		} else if kind == C.ATTENTION_SCORE && op.W != nil {
			params.indexed = C.WM_BLOCK_MASK
		}
		params.outStep, params.xStep = C.uint(step[op.Dst]), C.uint(step[op.X])
		params.yStep, params.wStep = C.uint(step[op.Y]), C.uint(step[op.W])
		if kind == C.ATTENTION_TRIPLET {
			params.yStep, params.wStep = 0, 0
		}
		params.state = C.uint(views[op.Dst].Offset)
		cmd := C.wm_op{kind: kind, groups: C.uint(op.Groups), minPosition: C.uint(op.MinPosition),
			out: bound[op.Dst].ptr, x: bound[op.X].ptr, y: bound[op.Y].ptr, weight: w.ptr, params: params}
		switch kind {
		case C.RESIDUAL_ADD, C.ACTIVATION_GATE, C.ACTIVATION_GEGLU, C.ACTIVATION_SQRELU, C.ACTIVATION_SILU, C.RESIDUAL_STREAMS_MIX, C.EXPERTS_SHARED, C.DRAFT_TAP, C.DRAFT_HISTORY, C.DRAFT_DFLASH_CONV:
			cmd.groups = C.uint((op.Width + 31) / 32)
		}
		if index >= len(p.Steps) {
			if kind == C.ATTENTION_POOL {
				// Predictor rolling sums follow the batched rows.
				cmd.params.state = C.uint(batch * op.Width)
			}
			if index == len(steps)-1 && kind == C.PROJECTION_DENSE {
				cmd.params.outStep = C.uint(p.Config.Vocab)
			}
			b.draftOps = append(b.draftOps, cmd)
			continue
		}
		if index >= p.Output {
			cmd.output = 1
		}
		b.commands = append(b.commands, cmd)
		if b.draft != nil {
			cmd.output = 0
			cmd.params.verify = 1
			if index == len(p.Steps)-1 {
				cmd.params.outStep = C.uint(p.Config.Vocab)
			}
			if view := views[op.Dst]; opt.MTP && view.Storage != nil {
				cmd.params.undo = C.uint(view.Storage.History)
			}
			b.verifyOps = append(b.verifyOps, cmd)
		}
	}
	index := b.linkHistory()
	b.layout = p.HistoryLayout(opt.Context)
	for i, r := range b.layout {
		slot, ok := index[bound[r.Buffer].ptr]
		if !ok {
			return errors.New("unbound decoder history")
		}
		b.layout[i].Slot = slot
		b.bindings[slot].shareable = b.bindings[slot].page > 0
		if view := views[r.Buffer]; view.Storage != nil {
			b.layout[i].Offset = view.Offset
		}
	}
	// Predictors can write provisional rows in their own caches and taps.
	// Alias only target history that the draft never writes.
	for _, op := range b.draftOps {
		if slot, ok := index[op.out]; ok {
			b.bindings[slot].shareable = false
		}
	}
	if (p.Config.Type == "muse_glimmer" || p.Config.Type == "gemma4") && p.Slots < opt.Context {
		for _, v := range p.SlidingKV() {
			slot, ok := index[bound[v].ptr]
			if !ok {
				return errors.New("sliding KV missing from session history")
			}
			b.rings = append(b.rings, stateCopy{slot: slot, bytes: C.size_t(v.N * 4)})
		}
	}
	b.updatePitch()
	return nil
}

func (b *Executor) updatePitch() {
	b.compactPitch = int(C.wm_prompt_pitch(b.device, &b.commands[0], C.int(len(b.commands))))
	b.fusedLimit = int(C.wm_fused_prompt_limit(b.device, &b.commands[0], C.int(len(b.commands))))
}
