//go:build linux && cgo && cuda && !kerneltest

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/kvpages"
)

type pageMapping struct {
	base           buffer
	capacity, page int
}

func kvGranularity() int { return int(C.wm_kv_granularity()) }

func (h historyBuffer) retainedBytes() int { return h.bytes }

func (m *pageMapping) reserve(capacity, page int) error {
	m.base = C.wm_kv_reserve(C.size_t(capacity))
	if m.base == nil {
		return errors.New("cannot reserve virtual address range for CUDA KV")
	}
	m.capacity, m.page = capacity, page
	return nil
}

func (m *pageMapping) resize(_ buffer, old deviceBuffer, size int) (deviceBuffer, error) {
	committed := int(C.wm_kv_resize(m.base, C.size_t(old.bytes), C.size_t(size), C.size_t(m.page)))
	if committed < size {
		return old, errors.New("cannot map CUDA KV pages")
	}
	return deviceBuffer{m.base, committed}, nil
}

func (m *pageMapping) close(v deviceBuffer) {
	C.wm_kv_release(m.base, C.size_t(v.bytes), C.size_t(m.capacity), C.size_t(m.page))
}

func (b *Executor) syncPrefix() error {
	if C.wm_kv_sync(b.device) != 0 {
		return errors.New("CUDA prefix transfer failed")
	}
	return nil
}

// Build the new mapping before dropping the old one. Share only complete
// pages. A private tail also handles packed rows that straddle a page.
func (b *Executor) mapRows(v kvStorage, src historyBuffer, live int, rewind bool) error {
	page := b.pageSize
	shared := live / page * page
	m := new(pageMapping)
	if err := m.reserve(src.pages.capacity, page); err != nil {
		return err
	}
	if shared > 0 && C.wm_kv_alias(m.base, src.ptr, C.size_t(shared), C.size_t(page)) != 0 {
		// A driver that cannot alias an allocation can still copy it.
		shared = 0
	}
	mapped := deviceBuffer{m.base, shared}
	view, err := m.resize(b.device, mapped, max(page, kvpages.Aligned(live, page)))
	if err != nil {
		m.close(mapped)
		return err
	}
	// A fork copies its tail with the other history below. A rewind
	// replaces its own source and must preserve the retained bytes first.
	if rewind && live > shared {
		off := C.size_t(shared)
		if C.wm_copy(b.device, view.ptr, off, src.ptr, off, C.size_t(live-shared)) != 0 || b.syncPrefix() != nil {
			m.close(view)
			return errors.New("CUDA copy-on-write failed")
		}
	}
	h := &b.history[v.slot]
	h.release()
	*h = historyBuffer{deviceBuffer: view, pages: m, shared: shared}
	b.bindings[v.slot].bind(view.ptr)
	b.kvRows = min(b.kvRows, view.bytes/v.rowBytes)
	return nil
}

func (b *Executor) mapPrefix(ctx context.Context, from *session, tokens int) (int64, error) {
	if b.pageSize == 0 {
		return 0, nil
	}
	var total int64
	for _, v := range b.kv {
		if !b.bindings[v.slot].shareable {
			continue
		}
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n := tokens * v.rowBytes
		h := &b.history[v.slot]
		if n < b.pageSize && h.shared == 0 {
			continue
		}
		src := &from.history[v.slot]
		if n > src.bytes {
			return 0, errors.New("unmapped CUDA prefix")
		}
		if err := b.mapRows(v, *src, n, false); err != nil {
			return 0, err
		}
		// Either branch can be edited first. Record ownership on both,
		// even if a later layer fails and the new prompt is abandoned.
		src.shared = max(src.shared, h.shared)
		rows := (h.shared + v.rowBytes - 1) / v.rowBytes
		from.sharedRows = max(from.sharedRows, rows)
		b.sharedRows = max(b.sharedRows, rows)
		total += int64(h.shared)
	}
	return total, nil
}

// PrepareKV detaches shared suffix pages before writing at pos. Keep
// whole immutable prefix pages mapped, copying at most one tail per buffer.
func (b *Executor) PrepareKV(pos int) error {
	if pos >= b.sharedRows {
		return nil
	}
	through := 0
	for _, v := range b.kv {
		h := &b.history[v.slot]
		if n := pos * v.rowBytes; n < h.shared {
			if err := b.mapRows(v, *h, n, true); err != nil {
				return err
			}
		}
		through = max(through, (h.shared+v.rowBytes-1)/v.rowBytes)
	}
	b.sharedRows = through
	return nil
}
