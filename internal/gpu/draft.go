//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/sampling"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

// A pooled predictor may have filled part of a group on the discarded
// branch. Recompute that group from its first target row on the next call.
func (b *Executor) rewindDraft(rows int) {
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
func (b *Executor) Propose(ctx context.Context, prefix []int, token, n int) ([]int, error) {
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
		if b.sampleWork != nil {
			var err error
			token, err = b.pick(ctx, b.draftOps, token, last+i, rows, false, graph.Sampling{TopK: 1})
			if err != nil {
				return nil, err
			}
		} else {
			scores, err := b.execute(ctx, b.draftOps, []int{token}, last+i, b.logits[:rows], false)
			if err != nil {
				return nil, err
			}
			token = sampling.Greedy(scores)
		}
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

func (b *Executor) Verify(ctx context.Context, ids []int, pos int) ([]float32, error) {
	if len(ids) > len(b.many)/len(b.logits) {
		return nil, errors.New("verification exceeds the configured block size")
	}
	return b.execute(ctx, b.verifyOps, ids, pos, b.many[:len(ids)*len(b.logits)], true)
}

func (b *Executor) Commit(used, written int) error {
	if used == written || len(b.snapshots) == 0 {
		return nil
	}
	// Each recurrent buffer saved the state after every proper prefix.
	if b.table != nil {
		b.table.Rewind(written - used)
	}
	for _, s := range b.snapshots {
		live := b.history[s.slot].ptr
		if C.wm_copy(b.device, live, s.offset, live, s.offset+C.size_t(used)*s.bytes, s.bytes) != 0 {
			return errors.New("cannot rewind rejected MTP token")
		}
	}
	return nil
}

func (b *Executor) maskedBlock(token, n int) ([]int, error) {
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

func (b *Executor) dflashEdges(ctx context.Context, pos int, ids []int) ([]float32, error) {
	return b.execute(ctx, b.draftOps, ids, pos, b.many[:len(ids)*muse.EdgeWidth], false)
}

func (b *Executor) parallelDraft(ctx context.Context, pos, token, n int) ([]int, error) {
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
		prev = sampling.Greedy(row[prev*k : prev*k+k])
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
