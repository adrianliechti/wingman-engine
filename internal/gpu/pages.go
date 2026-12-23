//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

import (
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/kvpages"
)

type historyBuffer struct {
	deviceBuffer
	pages  *pageMapping
	shared int // complete CUDA pages in the immutable prefix, in bytes
}

func (h *historyBuffer) release() {
	if h.pages == nil {
		h.deviceBuffer.release()
		return
	}
	h.pages.close(h.deviceBuffer)
	*h = historyBuffer{}
}

func (h historyBinding) allocatePages(device buffer) (historyBuffer, error) {
	m := new(pageMapping)
	if err := m.reserve(kvpages.Aligned(h.initial, h.page), h.page); err != nil {
		return historyBuffer{}, err
	}
	v, err := m.resize(device, deviceBuffer{}, h.page)
	if err != nil {
		m.close(deviceBuffer{})
		return historyBuffer{}, err
	}
	return historyBuffer{deviceBuffer: v, pages: m}, nil
}

// Reserve a stable virtual range for the entire linear history but commit
// only the first block. Amortize Metal view creation across at least 64
// tokens. CUDA uses the device's own minimum allocation granularity.
func (b *Executor) bindPages(size, limit int) (buffer, error) {
	row := size / limit
	page := b.pageSize
	if Backend != "cuda" {
		page = min(kvpages.Aligned(size, page), kvpages.Aligned(64*row, page))
	}
	binding := historyBinding{initial: size, page: page}
	h, err := binding.allocatePages(b.device)
	if err != nil {
		return nil, err
	}
	if b.kvLimit == 0 {
		b.kvRows, b.kvLimit = limit, limit
	}
	b.kvRows = min(b.kvRows, h.bytes/row)
	b.kv = append(b.kv, kvStorage{slot: len(b.history), rowBytes: row})
	b.history = append(b.history, h)
	b.bindings = append(b.bindings, binding)
	return h.ptr, nil
}

func (b *Executor) resizePages(rows int, trim bool) error {
	// On partial failure keep the actual size of each mapping and a safe
	// lower bound on their common capacity. A later request may retry.
	if trim {
		b.kvRows = min(b.kvRows, rows)
	}
	available := b.kvLimit
	for _, v := range b.kv {
		h := &b.history[v.slot]
		binding := b.bindings[v.slot]
		size := max(binding.page, kvpages.Aligned(rows*v.rowBytes, binding.page))
		if (trim && size < h.retainedBytes()) || (!trim && size > h.bytes) {
			next, err := h.pages.resize(b.device, h.deviceBuffer, size)
			if err != nil {
				return fmt.Errorf("resize paged KV to %d bytes: %w", size, err)
			}
			h.deviceBuffer = next
			h.shared = min(h.shared, next.bytes)
			binding.bind(next.ptr)
		}
		available = min(available, h.bytes/v.rowBytes)
	}
	b.kvRows = available
	return nil
}

// TrimKV releases complete suffix pages only. A failed trim costs memory,
// but it never invalidates the live prefix or prevents the next request.
func (b *Executor) TrimKV(rows int) {
	if b.pageSize > 0 && rows < b.kvRows {
		_ = b.resizePages(rows, true)
	}
}
