//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func (b *Executor) ForwardToken(ctx context.Context, token, pos int, p graph.Sampling) (int, error) {
	b.rewindDraft(max(0, pos-1))
	return b.pick(ctx, b.commands, token, pos, len(b.logits), true, p)
}

func (b *Executor) pick(ctx context.Context, ops []C.wm_op, token, pos, count int, target bool, p graph.Sampling) (int, error) {
	if b.sampleWork == nil || p.TopK < 0 || p.TopK > C.WM_SAMPLE_K || count < 1 || count > len(b.logits) ||
		p.TopK != 1 && p.Temperature <= 0 || p.TopK == 0 && p.TopP > 0 && p.TopP < 1 {
		return -1, errors.New("invalid device sampling parameters")
	}
	uniform := C.float(p.Uniform)
	draw := C.wm_sampling{count: C.uint(count), k: C.uint(p.TopK), previous: C.uint(token),
		scale: C.float(p.Scale), cap: C.float(p.Cap), penalty: C.float(p.Penalty), temperature: C.float(p.Temperature),
		topP: C.float(p.TopP), minP: C.float(p.MinP), uniform: uniform, remainder: C.float(p.Uniform - float64(uniform))}
	if p.Reset {
		draw.reset = 1
	}
	id, err := b.dispatch(ctx, ops, []int{token}, pos, b.logits[:1], target, &draw)
	if err != nil {
		return -1, err
	}
	if id[0] < 0 {
		return -1, nil
	}
	if !(id[0] < float32(count)) || float32(int(id[0])) != id[0] {
		return -1, errors.New("invalid device sampling result")
	}
	return int(id[0]), nil
}
