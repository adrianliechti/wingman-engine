//go:build linux && cgo && cuda && !kerneltest

package gpu

// #include "gpu.h"
import "C"

import "errors"

type pageMapping struct {
	base           buffer
	capacity, page int
}

func kvGranularity() int { return int(C.wm_kv_granularity()) }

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
