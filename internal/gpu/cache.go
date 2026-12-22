//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"fmt"
)

// Metal makes the whole bound buffer resident. Grow linear history in steps so
// a large advertised window doesn't force unused rows into GPU memory. The
// previous command has finished, so only one matrix needs a second copy at
// a time. Every command list must keep referring to the same storage.
func (b *Executor) growKV(ctx context.Context, end int) error {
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

// Only the recurrent state is copied. The KV prefix remains in place.
func (b *Executor) Checkpoint(save bool) error {
	if b.table != nil {
		b.table.Checkpoint(save)
	}
	return b.copyState(b.snapshots, save)
}

// A sliding window checkpoint is optional. On a device without room
// for another window, subsequent retries simply recompute the prompt.
func (b *Executor) WindowCheckpoint(save bool) bool {
	return len(b.rings) > 0 && b.copyState(b.rings, save) == nil
}

func (b *Executor) copyState(states []stateCopy, save bool) error {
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
