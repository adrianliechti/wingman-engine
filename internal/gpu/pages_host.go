//go:build cgo && (darwin || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"context"
	"errors"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/kvpages"
)

type pageMapping struct {
	kvpages.Host
}

func kvGranularity() int { return kvpages.PageSize }

func (m *pageMapping) reserve(capacity, page int) error {
	var err error
	m.Host, err = kvpages.Reserve(capacity)
	return err
}

func (m *pageMapping) resize(device buffer, old deviceBuffer, size int) (deviceBuffer, error) {
	ptr := C.wm_view(device, unsafe.Pointer(&m.Data[0]), C.size_t(size))
	if ptr == nil {
		return old, errors.New("cannot bind paged KV on Metal")
	}
	if Backend == "metal" {
		old.release()
	}
	m.Resize(size)
	return deviceBuffer{ptr, size}, nil
}

func (m *pageMapping) close(v deviceBuffer) {
	if Backend == "metal" {
		v.release()
	}
	m.Close()
}

// Host and Metal prefixes use direct copies into independent mappings.
func (b *Executor) mapPrefix(context.Context, *session, int) (int64, error) { return 0, nil }
func (b *Executor) PrepareKV(int) error                                     { return nil }
func (b *Executor) syncPrefix() error                                       { return nil }
