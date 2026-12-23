//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"io"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func (b *Executor) HistoryBytes(tokens int, full bool) int64 {
	return b.layout.Bytes(tokens, full)
}

func (b *Executor) moveHistory(r graph.HistoryRegion, offset int, data []byte, restore bool) error {
	buf := b.history[r.Slot]
	var load C.int
	if restore {
		load = 1
	}
	if 4*offset+len(data) > buf.bytes || C.wm_transfer(b.device, buf.ptr, C.size_t(4*offset), unsafe.Pointer(&data[0]), C.size_t(len(data)), load) != 0 {
		return errors.New("GPU history copy failed")
	}
	return nil
}

func (b *Executor) SaveHistory(ctx context.Context, dst io.Writer, tokens int, full bool) error {
	return b.layout.Transfer(ctx, tokens, full, nil, dst, b.moveHistory)
}

func (b *Executor) LoadHistory(ctx context.Context, src io.Reader, ids []int, full bool) error {
	if full {
		if err := b.PrepareKV(0); err != nil {
			return err
		}
	}
	if err := b.growKV(ctx, len(ids)); err != nil {
		return err
	}
	if err := b.layout.Transfer(ctx, len(ids), full, src, nil, b.moveHistory); err != nil {
		return err
	}
	if b.table != nil {
		b.table.Resume(ids)
	}
	if full {
		b.draftReady = 0
	} else {
		b.rewindDraft(max(0, len(ids)-1))
	}
	return nil
}

// CopyPrefix copies live rows directly between two decoder histories. The
// dormant donor can be evicted immediately after this method returns.
func (b *Executor) CopyPrefix(ctx context.Context, p graph.PrefixSource) (int64, error) {
	from := p.Session.(*session)
	shared, err := b.mapPrefix(ctx, from, len(p.Tokens))
	if err != nil {
		return 0, err
	}
	if err := b.growKV(ctx, len(p.Tokens)); err != nil {
		return 0, err
	}
	// Recurrent layers can share a slot with independent byte offsets.
	saved := make(map[int]stateCopy)
	if !p.External {
		for _, s := range from.snapshots {
			saved[s.slot] = s
		}
		if p.SavedWindow {
			for _, s := range from.rings {
				saved[s.slot] = s
			}
		}
	}
	err = b.layout.CopyPrefix(ctx, p, func(r graph.HistoryRegion, offset, words int, checkpoint bool) error {
		src := from.history[r.Slot].deviceBuffer
		dst := b.history[r.Slot]
		d, o, n := 4*offset, 4*offset, 4*words
		if checkpoint {
			old := saved[r.Slot]
			src = deviceBuffer{old.saved, int(old.bytes)}
			o -= int(old.offset)
		}
		// A CUDA mapping already references the complete shared pages.
		if dst.shared > 0 {
			d += dst.shared
			o += dst.shared
			n -= dst.shared
		}
		if src.ptr == nil || o < 0 || n < 0 || d+n > dst.bytes || o+n > src.bytes {
			return errors.New("invalid prefix history")
		}
		if n > 0 && C.wm_copy(b.device, dst.ptr, C.size_t(d), src.ptr, C.size_t(o), C.size_t(n)) != 0 {
			return errors.New("GPU prefix copy failed")
		}
		return nil
	})
	if syncErr := b.syncPrefix(); err == nil {
		err = syncErr
	}
	if err != nil {
		return 0, err
	}
	if b.table != nil {
		b.table.Resume(p.Tokens)
	}
	b.draftReady = 0
	return shared, nil
}
