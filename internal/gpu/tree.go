//go:build cgo && (darwin || (linux && cuda)) && !kerneltest

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"runtime"

	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

func (b *Executor) VerifyTree(ctx context.Context, token, pos, n int) ([]int, []uint8, []float32, error) {
	if err := b.PrepareKV(pos); err != nil {
		return nil, nil, nil, err
	}
	mask, err := b.maskedBlock(token, n)
	if err != nil {
		return nil, nil, nil, err
	}
	edges, err := b.dflashEdges(ctx, pos, mask)
	if err != nil {
		return nil, nil, nil, err
	}
	ids, parents, err := muse.DraftTree(edges, token, len(b.logits))
	if err != nil {
		return nil, nil, nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, nil, nil, err
	}
	for i, id := range ids {
		b.tokens[i] = C.int(id)
	}
	scores := b.many[:len(ids)*len(b.logits)]
	var msg [C.WM_ERROR_SIZE]C.char
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if C.wm_verify_tree(b.device, &b.verifyOps[0], C.int(len(b.verifyOps)), &b.tokens[0], C.int(len(ids)), C.int(pos),
		(*C.uchar)(&parents[0]), (*C.float)(&scores[0]), C.size_t(len(scores)*4), &msg[0]) != 0 {
		return nil, nil, nil, errors.New(C.GoString(&msg[0]))
	}
	return ids, parents, scores, nil
}

func (b *Executor) KeepPath(pos int, path []uint8) error {
	for i, row := range path {
		if int(row) != i {
			if C.wm_keep_path(b.device, &b.verifyOps[0], C.int(len(b.verifyOps)), C.int(pos), (*C.uchar)(&path[0]), C.int(len(path))) != 0 {
				return errors.New("failed to compact DFlash-2 history")
			}
			break
		}
	}
	return nil
}
