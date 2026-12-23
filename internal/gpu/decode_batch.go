//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"runtime"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Reuse the small multi-vector projection kernels. A wider prompt can use
// different accumulation precision and must not be treated as decode.
const maxDecodeRows = graph.MaxDecodeRows

func (b *Executor) DecodeBatchSize() int {
	// Staged experts need a readback after each router in ordinary dispatch.
	if b.group == nil || b.experts != nil {
		return 1
	}
	return min(maxDecodeRows, b.chunk)
}

type decodeWorkspace struct {
	limit  int
	output buffer
	logits []float32
	plans  [maxDecodeRows + 1]decodePlan
}

type decodePlan struct {
	ops     []C.wm_op
	private []decodeBinding
}

type decodeBinding struct {
	index, row int
	slots      [4]int // one-based history slots for output, x, y and weight
}

// Keep the selector and its three consumers together: either backend can
// fuse them. Each private triplet reuses the first row of score scratch,
// whose allocation may be smaller than the full attention window times n.
func privateSpan(op *C.wm_op, history map[buffer]int) int {
	switch op.kind {
	case C.ATTENTION_SELECT_BLOCKS:
		return 4
	case C.ATTENTION_SCORE:
		return 3
	case C.ATTENTION_ROPE, C.NORMALIZATION_INKLING_CLIP:
		return 1
	}
	if op.minPosition != 0 || history[op.out] != 0 || history[op.x] != 0 || history[op.y] != 0 || history[op.weight] != 0 {
		return 1
	}
	return 0
}

func (p *decodePlan) addPrivate(op C.wm_op, row int, history map[buffer]int) {
	idx := decodeBinding{index: len(p.ops), row: row}
	op.decodeRows = 1
	steps := [4]C.uint{op.params.outStep, op.params.xStep, op.params.yStep, op.params.wStep}
	switch op.kind {
	case C.ATTENTION_SCORE, C.ATTENTION_INKLING_SOFTMAX:
		steps[0] = 0
	case C.ATTENTION_SOFTMAX:
		steps[0], steps[1] = 0, 0
	case C.ATTENTION_MIX:
		steps[1] = 0
	}
	for k, ref := range [4]*buffer{&op.out, &op.x, &op.y, &op.weight} {
		if slot := history[*ref]; slot != 0 {
			idx.slots[k] = slot
		} else if offset := C.uint(row) * steps[k]; offset != 0 {
			if Backend == "metal" {
				op.offset[k] = offset
			} else {
				*ref = unsafe.Add(*ref, uintptr(offset)*4)
			}
		}
	}
	p.private = append(p.private, idx)
	p.ops = append(p.ops, op)
}

// Build once for each active row count. Shared projections and expert
// kernels consume the whole batch. Only operations that touch a private
// history or position are repeated, within the same native submission.
func (b *Executor) planDecode(n int) *decodePlan {
	p := &b.group.plans[n]
	if len(p.ops) > 0 {
		return p
	}
	history := make(map[buffer]int, len(b.history))
	for i, v := range b.history {
		history[v.ptr] = i + 1
	}
	p.ops = make([]C.wm_op, 0, len(b.commands))
	for j := 0; j < len(b.commands); {
		op := b.commands[j]
		span := privateSpan(&op, history)
		if span == 0 {
			op.output = 0 // project every active row, including the vocabulary
			op.decodeRows = C.uint(n)
			p.ops = append(p.ops, op)
			j++
			continue
		}
		for row := range n {
			for _, single := range b.commands[j : j+span] {
				p.addPrivate(single, row, history)
			}
		}
		j += span
	}
	last := &p.ops[len(p.ops)-1]
	last.out = b.group.output
	last.params.outStep = C.uint(len(b.logits))
	return p
}

func (p *decodePlan) bind(rows []graph.DecodeRow) {
	for _, v := range p.private {
		op := &p.ops[v.index]
		row := rows[v.row]
		s := row.Session.(*session)
		op.params.position = C.uint(row.Pos)
		for k, ref := range [4]*buffer{&op.out, &op.x, &op.y, &op.weight} {
			if slot := v.slots[k]; slot != 0 {
				*ref = s.history[slot-1].ptr
			}
		}
	}
}

// ForwardBatch advances one token in each supplied session. All validation
// and optional workspace allocation precede any changes to decoder state.
// The caller owns the returned rows and the original session stays bound.
func (b *Executor) ForwardBatch(ctx context.Context, rows []graph.DecodeRow) (bool, error) {
	n, vocab := len(rows), len(b.logits)
	g := b.group
	if n < 2 || n > b.DecodeBatchSize() || b.positions != nil {
		return false, nil
	}
	for i, row := range rows {
		s, ok := row.Session.(*session)
		if !ok || s == nil || s.owner != g || s.positions != nil || len(s.mediaRows) != 0 ||
			row.Pos < 0 || row.Pos >= g.limit || row.Token < 0 || row.Token >= vocab || len(row.Logits) != vocab {
			return false, nil
		}
		for _, prev := range rows[:i] {
			if prev.Session == s {
				return false, nil
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return true, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if g.output == nil {
		size := min(maxDecodeRows, b.chunk) * vocab
		g.output = C.wm_buffer(b.device, nil, C.size_t(4*size))
		if g.output == nil {
			return false, nil
		}
		b.buffers = append(b.buffers, g.output)
		g.logits = make([]float32, size)
	}
	defer b.BindSession(b.session)
	width := len(b.lexical) / len(b.tokens)
	for i, row := range rows {
		b.BindSession(row.Session)
		if err := b.PrepareKV(row.Pos); err != nil {
			return true, err
		}
		if err := b.growKV(ctx, row.Pos+1); err != nil {
			return true, err
		}
		b.rewindDraft(max(0, row.Pos-1))
		b.tokens[i] = C.int(row.Token)
		if b.table != nil {
			if err := b.table.Fetch(b.lexical[i*width:(i+1)*width], []int{row.Token}, row.Pos); err != nil {
				return true, err
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return true, err
	}
	if width > 0 && C.wm_write(b.device, b.ple, unsafe.Pointer(&b.lexical[0]), C.size_t(4*width*n)) != 0 {
		return true, errors.New("batched n-gram upload failed")
	}
	p := b.planDecode(n)
	p.bind(rows)
	var msg [C.WM_ERROR_SIZE]C.char
	if C.wm_run(b.device, &p.ops[0], C.int(len(p.ops)), &b.tokens[0], C.int(n), 0, (*C.float)(&g.logits[0]), C.size_t(4*n*vocab), &msg[0]) != 0 {
		return true, errors.New(C.GoString(&msg[0]))
	}
	for i, row := range rows {
		copy(row.Logits, g.logits[i*vocab:(i+1)*vocab])
	}
	return true, nil
}
