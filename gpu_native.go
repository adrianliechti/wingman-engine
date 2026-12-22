//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package engine

/*
#cgo darwin,!kerneltest LDFLAGS: -framework Metal -framework MetalPerformanceShaders -framework Foundation
#cgo linux,cuda,!kerneltest LDFLAGS: ${SRCDIR}/.cache/libwingman_cuda.a -lcudart_static -lstdc++ -ldl -lpthread -lrt
#include <stdlib.h>
#include "native/gpu.h"
*/
import "C"

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"time"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

//go:embed native/params.h
var paramsSource string

//go:embed native/kernels.metal
var kernelSource string

//go:embed native/qwen4.metal
var q4Source string

//go:embed native/inkling.metal
var inklingSource string

//go:embed native/mistral.metal
var mistralSource string

//go:embed native/dflash.metal
var dflashSource string

//go:embed native/selector.metal
var selectorSource string

//go:embed native/prefill.metal
var prefillSource string

//go:embed native/experts.metal
var expertsSource string

//go:embed native/decode.metal
var decodeSource string

type buffer = unsafe.Pointer
type deviceWeight struct {
	ptr              buffer
	format, elements C.uint
	q4Group64        C.uint
}

type stateCopy struct {
	live, saved   buffer
	offset, bytes C.size_t
}

type kvStorage struct {
	slot, rowBytes int
}

const kvPageRows = 4096

type nativeGPU struct {
	media                    mediaInput
	inkling, visionAttention bool
	draft                    *graph.Draft
	draftOps, verifyOps      []C.wm_op
	draftReady               int
	many                     []float32
	snapshots                []stateCopy
	rings                    []stateCopy
	device                   buffer
	buffers                  []buffer
	kv                       []kvStorage
	kvRows, kvLimit          int
	commands                 []C.wm_op
	historyOps, minTail      int
	logits                   []float32
	table                    graph.Table
	mapped                   []*checkpoint.Weight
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
	src := C.CString(paramsSource + "\n" + kernelSource + "\n" + q4Source + "\n" + mistralSource + "\n" + inklingSource + "\n" + dflashSource + "\n" + selectorSource + "\n" + prefillSource + "\n" + expertsSource + "\n" + decodeSource)
	defer C.free(unsafe.Pointer(src))
	var msg [C.WM_ERROR_SIZE]C.char
	device := C.wm_open(src, &msg[0])
	if device == nil {
		return nil, errors.New(C.GoString(&msg[0]))
	}
	return device, nil
}

func newGPU(p *graph.Program, opt Options) (runner, error) {
	c := p.Config
	if opt.Backend != nativeBackend {
		return nil, fmt.Errorf("this build supports %s, requested %s", nativeBackend, opt.Backend)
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
	b := &nativeGPU{device: device, logits: make([]float32, p.Steps[len(p.Steps)-1].Dst.N), inkling: c.Type == "inkling2_loop", visionAttention: p.VisionAttention}
	if err := b.bindProgram(p, opt); err != nil {
		b.close()
		return nil, err
	}
	return b, nil
}

func (b *nativeGPU) bindMedia(m mediaInput) (func(), error) {
	var positions buffer
	// RoPE has no weight. Bind the three-axis positions in that slot for
	// the duration of this request, including target verification.
	set := func(ptr buffer, enabled C.uint) {
		for _, ops := range [][]C.wm_op{b.commands, b.verifyOps, b.draftOps} {
			for i := range ops {
				if ops[i].kind == C.Q_ROPE4 {
					ops[i].weight = ptr
					ops[i].params.mrope = enabled
				}
			}
		}
	}
	if len(m.positions) > 0 {
		positions = C.wm_buffer(b.device, unsafe.Pointer(&m.positions[0]), C.size_t(12*len(m.positions)))
		if positions == nil {
			return nil, errors.New("cannot upload Qwen vision positions")
		}
		set(positions, 1)
	}
	b.media = m
	return func() {
		b.media = mediaInput{}
		if positions != nil {
			set(b.ple, 0)
			C.wm_release(positions)
		}
	}, nil
}
func (b *nativeGPU) close() {
	if b.table != nil {
		b.table.Close()
	}
	for _, p := range b.buffers {
		C.wm_release(p)
	}
	C.wm_close(b.device)
	for _, w := range b.mapped {
		w.Close()
	}
}

func (b *nativeGPU) forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	b.rewindDraft(max(0, pos-1))
	return b.execute(ctx, b.commands, ids, pos, b.logits, true)
}

// Metal makes the whole bound buffer resident. Grow linear history in steps so
// a large advertised window doesn't force unused rows into GPU memory. The
// previous command has finished, so only one matrix needs a second copy at
// a time. Every command list must keep referring to the same storage.
func (b *nativeGPU) growKV(ctx context.Context, end int) error {
	if len(b.kv) == 0 || end <= b.kvRows {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if end > b.kvLimit {
		return fmt.Errorf("KV position %d exceeds context %d", end, b.kvLimit)
	}
	rows := min(b.kvLimit, (max(end, b.kvRows+b.kvRows/2)+kvPageRows-1)/kvPageRows*kvPageRows)
	for _, v := range b.kv {
		old := b.buffers[v.slot]
		next := C.wm_buffer(b.device, nil, C.size_t(rows*v.rowBytes))
		if next == nil {
			return fmt.Errorf("cannot allocate %d KV rows on GPU", rows)
		}
		if C.wm_copy(b.device, next, 0, old, 0, C.size_t(b.kvRows*v.rowBytes)) != 0 {
			C.wm_release(next)
			return errors.New("cannot copy KV history on GPU")
		}
		for _, list := range [][]C.wm_op{b.commands, b.verifyOps, b.draftOps} {
			for i := range list {
				op := &list[i]
				for _, binding := range []*buffer{&op.out, &op.x, &op.y, &op.weight} {
					if *binding == old {
						*binding = next
					}
				}
			}
		}
		b.buffers[v.slot] = next
		C.wm_release(old)
	}
	b.kvRows = rows
	return nil
}

func (b *nativeGPU) planAttention(steps []graph.Step, workspace int) map[*graph.Buffer]bool {
	// Attention and the learned indexer use separate scratch buffers.
	// Mistral scores a fixed number of selected keys per head, plus one
	// index score per position. Qwen and Muse can use full score rows.
	scores := make(map[*graph.Buffer]bool)
	blockMask := true
	for _, op := range steps {
		switch op.Kind {
		case "score":
			scores[op.Dst] = true
			if op.W == nil || op.Indirect || op.KVBits != 0 {
				blockMask = false
			}
			b.scoreHeads = max(b.scoreHeads, op.Groups)
			b.scoreWidth = max(b.scoreWidth, op.Dst.N)
		case "index_score", "m_index":
			b.chunk = min(b.chunk, max(1, workspace/op.Dst.N))
		}
	}
	if blockMask && b.scoreWidth > 0 {
		// Before the compact path takes over, a full chunk can end at
		// most one batch past the dense boundary. Short tails still
		// need a dense row per query. If compact kernels are disabled,
		// batchSize splits later requests to fit the same allocation.
		dense := b.scoreHeads * (2*C.WM_QWEN_BUDGET + b.chunk) * b.chunk
		tail := b.scoreWidth * min(16, b.chunk)
		workspace = min(workspace, max(dense, tail))
	}
	b.scoreSpace = max(workspace, b.scoreWidth)
	return scores
}

// A chunk needs enough score space for its last query. Earlier queries
// use the same pitch, even though fewer keys are visible to them.
func (b *nativeGPU) batchSize(pos, remaining int, prompt bool) int {
	n := min(b.chunk, remaining)
	if prompt && len(b.media.rows) > 0 {
		visual := b.media.rows[pos] != nil
		if b.visionAttention && visual {
			// A Gemma image is one attention block. The direct kernel
			// does not need space for materialized attention scores.
			n = min(len(b.tokens), remaining)
			for i := 1; i < n; i++ {
				if b.media.rows[pos+i] == nil {
					return i
				}
			}
			return n
		}
		for i := 1; i < n; i++ {
			if (b.media.rows[pos+i] != nil) != visual {
				n = i
				break
			}
		}
	}
	if n == 0 || b.scoreWidth == 0 {
		return n
	}
	// Some backends can split attention into slices or keep scores in
	// registers. The whole target graph must support the current chunk.
	if prompt && n >= C.WM_FUSED_MIN && pos+n <= b.fusedLimit {
		return n
	}
	// Long Qwen prompts can reuse the same allocation for a larger
	// batch when all attention layers use the compact score kernels.
	if prompt && b.compactPitch > 0 && pos >= 2*C.WM_QWEN_BUDGET && n >= 16 && n*b.compactPitch <= b.scoreSpace {
		return n
	}
	return min(n, b.scoreSpace/min(b.scoreWidth, b.scoreHeads*(pos+n)))
}

// Replace each attention triplet for a block of image embeddings.
// Absolute positions and K/V slots still come from the normal program.
// Global heads remain causal. Only sliding layers see future patches.
func gemmaMediaOps(ops []C.wm_op) []C.wm_op {
	media := make([]C.wm_op, 0, len(ops))
	for i := 0; i < len(ops); i++ {
		op := ops[i]
		if op.kind == C.SCORE {
			mix := ops[i+2]
			op.kind, op.out, op.weight = C.CAUSAL_ATTENTION, mix.out, mix.y
			op.params.outStep = mix.params.outStep
			op.params.queryScale = C.float(1 / math.Sqrt(float64(op.params.width)))
			i += 2
		}
		media = append(media, op)
	}
	return media
}

func (b *nativeGPU) execute(ctx context.Context, commands []C.wm_op, ids []int, pos int, scores []float32, target bool) ([]float32, error) {
	var msg [C.WM_ERROR_SIZE]C.char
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
		if prompt && b.media.rows[pos+i] != nil {
			// Replace the lookup while keeping the actual placeholder IDs
			// for Qwen's n-gram history. Every residual stream starts alike.
			first := commands[0]
			rows := make([]float32, 0, n*int(first.groups)*int(first.params.width))
			for j := range n {
				for range int(first.groups) {
					rows = append(rows, b.media.rows[pos+i+j]...)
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
		rc := C.wm_run(b.device, &ops[0], C.int(len(ops)), &b.tokens[0], C.int(n), C.int(pos+i), out, C.size_t(len(scores)*4), &msg[0])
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
		if rc != 0 {
			return nil, errors.New(C.GoString(&msg[0]))
		}
		i, n = first, nextSize
	}
	return scores, nil
}

// Validate large cached matrices while earlier ones are being uploaded.
// Only the binding thread converts uncached weights or calls the GPU.
type mappedWeights struct {
	opt       Options
	remaining []*graph.Buffer
	pending   map[*graph.Buffer]<-chan *checkpoint.Weight
}

func prefetchWeights(buffers []*graph.Buffer, opt Options) *mappedWeights {
	r := &mappedWeights{opt: opt, remaining: buffers, pending: make(map[*graph.Buffer]<-chan *checkpoint.Weight)}
	r.advance()
	return r
}

func (r *mappedWeights) advance() {
	dir := r.opt.CacheDir
	limit := min(8, runtime.GOMAXPROCS(0))
	for dir != "" && len(r.pending) < limit && len(r.remaining) > 0 {
		v := r.remaining[0]
		r.remaining = r.remaining[1:]
		bits := v.Bits(r.opt.Bits, r.opt.ExpertBits)
		if v.Packed != nil || v.Tensor.Size < 16<<20 || !v.Tensor.Packed(bits) {
			continue
		}
		t := weightTensor(v, r.opt)
		ready := make(chan *checkpoint.Weight, 1)
		r.pending[v] = ready
		go func() { ready <- t.MapCached(bits, dir) }()
	}
}

func (r *mappedWeights) load(v *graph.Buffer) (*checkpoint.Weight, []float32, error) {
	if ready := r.pending[v]; ready != nil {
		w := <-ready
		delete(r.pending, v)
		r.advance()
		if w != nil {
			return w, nil, nil
		}
	}
	return loadBuffer(v, r.opt)
}

// Failed opens must also join the readers and release unused mappings.
func (r *mappedWeights) close() {
	for _, ready := range r.pending {
		if w := <-ready; w != nil {
			w.Close()
		}
	}
	clear(r.pending)
}

func (b *nativeGPU) bindProgram(p *graph.Program, opt Options) error {
	kinds := map[string]C.wm_kernel{
		"project":       C.PROJECT,
		"ik_push":       C.IK_PUSH,
		"ik_depth":      C.IK_DEPTH,
		"ik_join":       C.IK_JOIN,
		"ik_control":    C.IK_CONTROL,
		"ik_conv":       C.IK_CONV,
		"ik_clip":       C.IK_CLIP,
		"ik_softmax":    C.IK_SOFTMAX,
		"ds_mix":        C.DS_MIX,
		"ds_mask":       C.DS_MASK,
		"ds_context":    C.DS_CONTEXT,
		"ds_input":      C.DS_INPUT,
		"ds_gate":       C.DS_GATE,
		"ds_add":        C.DS_ADD,
		"ds_pick":       C.DS_PICK,
		"pack_kv":       C.PACK_KV,
		"dflash_conv":   C.DFLASH_CONV,
		"dflash_top":    C.DFLASH_TOP,
		"dflash_codes":  C.DFLASH_CODES,
		"dflash_edges":  C.DFLASH_EDGES,
		"tap":           C.TAP,
		"history":       C.HISTORY,
		"m_read":        C.M_READ,
		"m_write":       C.M_WRITE,
		"m_qkv":         C.M_QKV,
		"m_gdp":         C.M_GDP,
		"m_norm":        C.M_NORM,
		"m_index":       C.M_INDEX,
		"m_select":      C.M_SELECT,
		"m_sqrelu":      C.M_SQRELU,
		"m_route":       C.M_ROUTE,
		"score":         C.SCORE,
		"softmax":       C.SOFTMAX,
		"mix":           C.MIX,
		"add":           C.ADD,
		"gate":          C.GATE,
		"geglu":         C.GEGLU,
		"embed4":        C.Q_EMBED4,
		"rms":           C.Q_RMS,
		"silu":          C.Q_SILU,
		"mix_streams":   C.Q_MIX_STREAMS,
		"inject":        C.Q_INJECT,
		"ple":           C.Q_PLE,
		"conv":          C.Q_CONV,
		"decay":         C.Q_DECAY,
		"l2":            C.Q_L2,
		"delta":         C.Q_DELTA,
		"gated_rms":     C.Q_GATED_RMS,
		"rope4":         C.Q_ROPE4,
		"gate4":         C.Q_GATE4,
		"route":         C.Q_ROUTE,
		"expert_in":     C.Q_EXPERT_IN,
		"expert_out":    C.Q_EXPERT_OUT,
		"shared":        C.Q_SHARED,
		"pool":          C.Q_POOL,
		"index_score":   C.Q_INDEX_SCORE,
		"select_blocks": C.Q_SELECT_BLOCKS,
	}
	// Softmax reuses the score rows in place. Bound this one workspace
	// independent of the KV cache and of the number of layers.
	key := "WINGMAN_METAL_BATCH"
	batch, maxBatch, workspace := 512, 1024, 48<<20
	if nativeBackend == "cuda" {
		key = "WINGMAN_CUDA_BATCH"
		maxBatch = C.WM_CUDA_MAX_BATCH
		batch, workspace = maxBatch, 528<<20
	}
	if p.Config.Type == "inkling2_loop" {
		if nativeBackend == "cuda" {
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
		if nativeBackend == "cuda" && p.Slots == opt.Context {
			maxBatch = muse.CUDABatch
		}
	}
	if p.Config.PromptBatch > 0 {
		batch = p.Config.PromptBatch
	} else {
		var err error
		batch, err = configuredBatch(key, batch, maxBatch)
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
		b.table = p.Table
		if err := b.table.Open(); err != nil {
			return err
		}
	}
	var upload []byte
	weights := prefetchWeights(p.Buffers, opt)
	defer weights.close()
	bound := map[*graph.Buffer]deviceWeight{}
	formats := map[string]int{"BF16": 1, "F16": 2, checkpoint.FractionalType: C.WM_FRACTIONAL, checkpoint.MXFP4Type: C.WM_MXFP4, checkpoint.NVFP4Type: C.WM_NVFP4, checkpoint.ExpertNVFP4Type: C.WM_EXPERT_NVFP4, checkpoint.MXFP8Type: C.WM_MXFP8}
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
				b.buffers = append(b.buffers, ptr)
				b.snapshots = append(b.snapshots, stateCopy{live: ptr, offset: C.size_t(4 * block.Rows), bytes: C.size_t(4 * block.History)})
			}
			bound[v] = deviceWeight{ptr: ptr}
			continue
		}
		if v.Packed != nil && nativeBackend == "metal" {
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
		if nativeBackend == "metal" && v.KVRows > kvPageRows {
			if v.KVRows != opt.Context || size%v.KVRows != 0 {
				return errors.New("invalid linear KV layout")
			}
			b.kvRows, b.kvLimit = kvPageRows, v.KVRows
			rowBytes := size / v.KVRows
			b.kv = append(b.kv, kvStorage{slot: len(b.buffers), rowBytes: rowBytes})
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
		if slot := slots[v]; slot != nil {
			scratch[slot] = ptr
		}
		b.buffers = append(b.buffers, ptr)
		bound[v] = deviceWeight{ptr: ptr, format: C.uint(format), elements: C.uint(v.N), q4Group64: q4Group64}
	}
	if (p.Config.Type == "muse_glimmer" || p.Config.Type == "gemma4") && p.Slots < opt.Context {
		for _, v := range p.SlidingKV() {
			b.rings = append(b.rings, stateCopy{live: bound[v].ptr, bytes: C.size_t(v.N * 4)})
		}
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
		kind, ok := kinds[op.Kind]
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
		if kind == C.SCORE {
			// The CUDA FP16 option applies to packed dense layers.
			// Keep source-precision runs as the reference.
			params.format = C.uint(opt.Bits)
		}
		if kind == C.PROJECT {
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
		} else if kind == C.SCORE && op.W != nil {
			params.indexed = C.WM_BLOCK_MASK
		}
		params.outStep, params.xStep = C.uint(step[op.Dst]), C.uint(step[op.X])
		params.yStep, params.wStep = C.uint(step[op.Y]), C.uint(step[op.W])
		params.state = C.uint(views[op.Dst].Offset)
		cmd := C.wm_op{kind: kind, groups: C.uint(op.Groups), minPosition: C.uint(op.MinPosition),
			out: bound[op.Dst].ptr, x: bound[op.X].ptr, y: bound[op.Y].ptr, weight: w.ptr, params: params}
		switch kind {
		case C.ADD, C.GATE, C.GEGLU, C.M_SQRELU, C.Q_SILU, C.Q_MIX_STREAMS, C.Q_SHARED, C.TAP, C.HISTORY, C.DFLASH_CONV:
			cmd.groups = C.uint((op.Width + 31) / 32)
		}
		if index >= len(p.Steps) {
			if kind == C.Q_POOL {
				// Predictor rolling sums follow the batched rows.
				cmd.params.state = C.uint(batch * op.Width)
			}
			if index == len(steps)-1 && kind == C.PROJECT {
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
	b.updatePitch()
	return nil
}

func (b *nativeGPU) updatePitch() {
	b.compactPitch = int(C.wm_prompt_pitch(b.device, &b.commands[0], C.int(len(b.commands))))
	b.fusedLimit = int(C.wm_fused_prompt_limit(b.device, &b.commands[0], C.int(len(b.commands))))
}

// Only the recurrent state is copied. The KV prefix remains in place.
func (b *nativeGPU) checkpoint(save bool) error {
	if b.table != nil {
		b.table.Checkpoint(save)
	}
	return b.copyState(b.snapshots, save)
}

// A sliding window checkpoint is optional. On a device without room
// for another window, subsequent retries simply recompute the prompt.
func (b *nativeGPU) windowCheckpoint(save bool) bool {
	return len(b.rings) > 0 && b.copyState(b.rings, save) == nil
}

func (b *nativeGPU) copyState(states []stateCopy, save bool) error {
	for i := range states {
		s := &states[i]
		if s.saved == nil {
			if !save {
				return errors.New("missing state checkpoint")
			}
			s.saved = C.wm_buffer(b.device, nil, s.bytes)
			if s.saved == nil {
				return errors.New("cannot allocate state checkpoint")
			}
			b.buffers = append(b.buffers, s.saved)
		}
		dst, src, d, o := s.live, s.saved, s.offset, C.size_t(0)
		if save {
			dst, src, d, o = src, dst, o, d
		}
		if C.wm_copy(b.device, dst, d, src, o, s.bytes) != 0 {
			return errors.New("state copy failed")
		}
	}
	return nil
}

// A pooled predictor may have filled part of a group on the discarded
// branch. Recompute that group from its first target row on the next call.
func (b *nativeGPU) rewindDraft(rows int) {
	if rows >= b.draftReady {
		return
	}
	b.draftReady = rows
	if b.draft.Pool > 0 {
		b.draftReady -= rows % b.draft.Pool
	}
}

// An MTP cache row is aligned with the target state at i and the
// token at i+1. Only the last uncached row needs the routed predictor.
func (b *nativeGPU) propose(ctx context.Context, prefix []int, token, n int) ([]int, error) {
	if b.draft.Cache == 0 {
		return b.parallelDraft(ctx, len(prefix), token, n)
	}
	if n < 1 || n >= len(b.many)/len(b.logits) {
		return nil, errors.New("invalid MTP block size")
	}
	// Qwen4's last draft step reads the preceding target row and taps
	// one provisional row beyond it. Reserve that row before dispatch.
	if err := b.growKV(ctx, len(prefix)+n); err != nil {
		return nil, err
	}
	last := len(prefix) - 1
	b.rewindDraft(last)
	if b.draftReady < last {
		if _, err := b.execute(ctx, b.draftOps[:b.draft.Cache], prefix[b.draftReady+1:], b.draftReady, nil, false); err != nil {
			return nil, err
		}
	}
	rows := proposalRows(b.draft.Shortlist, b.draft.SpecialStart, len(b.logits), prefix, token)
	b.draftOps[len(b.draftOps)-1].groups = C.uint(rows)
	guesses := make([]int, n)
	for i := range guesses {
		scores, err := b.execute(ctx, b.draftOps, []int{token}, last+i, b.logits[:rows], false)
		if err != nil {
			return nil, err
		}
		token = sample(scores, 0, nil)
		if token < 0 {
			return nil, errors.New("non-finite MTP logits")
		}
		guesses[i] = token
	}
	// Only the first prediction used true target hidden states. The
	// predictor preserves that row's pool slot across provisional rows.
	b.draftReady = last + 1
	return guesses, nil
}

func (b *nativeGPU) verify(ctx context.Context, ids []int, pos int) ([]float32, error) {
	if len(ids) > len(b.many)/len(b.logits) {
		return nil, errors.New("verification exceeds the configured block size")
	}
	return b.execute(ctx, b.verifyOps, ids, pos, b.many[:len(ids)*len(b.logits)], true)
}

func (b *nativeGPU) commit(used, written int) error {
	if used == written || len(b.snapshots) == 0 {
		return nil
	}
	// Each recurrent buffer saved the state after every proper prefix.
	if b.table != nil {
		b.table.Rewind(written - used)
	}
	for _, s := range b.snapshots {
		if C.wm_copy(b.device, s.live, s.offset, s.live, s.offset+C.size_t(used)*s.bytes, s.bytes) != 0 {
			return errors.New("cannot rewind rejected MTP token")
		}
	}
	return nil
}

func (b *nativeGPU) maskedBlock(token, n int) ([]int, error) {
	if n < 1 || n >= len(b.many)/len(b.logits) || n >= len(b.tokens) {
		return nil, errors.New("invalid masked draft block size")
	}
	ids := make([]int, n+1)
	ids[0] = token
	for i := 1; i < len(ids); i++ {
		ids[i] = b.draft.Mask
	}
	return ids, nil
}

func (b *nativeGPU) dflashEdges(ctx context.Context, pos int, ids []int) ([]float32, error) {
	return b.execute(ctx, b.draftOps, ids, pos, b.many[:len(ids)*muse.EdgeWidth], false)
}

func (b *nativeGPU) parallelDraft(ctx context.Context, pos, token, n int) ([]int, error) {
	ids, err := b.maskedBlock(token, n)
	if err != nil {
		return nil, err
	}
	if per := b.draft.MarkovSteps; per != 0 {
		if pos == 0 {
			return nil, errors.New("DSpark needs a target context")
		}
		count := len(b.draftOps) - (b.draft.Block-1-n)*per
		// Every mask sees the same preceding window plus the block.
		for i := range b.draftOps[:count] {
			if b.draftOps[i].params.bidirectional != 0 && b.draft.Steps[i].Window > 0 {
				b.draftOps[i].params.window = C.uint(b.draft.Steps[i].Window + len(ids))
			}
		}
		guesses, err := b.execute(ctx, b.draftOps[:count], ids, pos, b.many[:n], false)
		if err != nil {
			return nil, err
		}
		for i, v := range guesses {
			if !(v >= 0 && v < float32(len(b.logits))) {
				return nil, errors.New("invalid DSpark proposal")
			}
			ids[i+1] = int(v)
		}
		return ids[1:], nil
	}
	const k, width = muse.Candidates, muse.EdgeWidth
	edges, err := b.dflashEdges(ctx, pos, ids)
	if err != nil {
		return nil, err
	}
	// Each step chooses a successor conditional on the selected candidate
	// from the previous position. The first row is the known anchor.
	prev := 0
	for t := 1; t < len(ids); t++ {
		row := edges[t*width : (t+1)*width]
		prev = sample(row[prev*k:prev*k+k], 0, nil)
		if prev < 0 {
			return nil, errors.New("non-finite DFlash-2 selector scores")
		}
		id := int(row[k*k+prev])
		if id < 0 || id >= len(b.logits) {
			return nil, errors.New("invalid DFlash-2 proposal")
		}
		ids[t] = id
	}
	return ids[1:], nil
}
