//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

type session struct {
	owner              *decodeWorkspace
	history            []historyBuffer
	snapshots, rings   []stateCopy
	kvRows, draftReady int
	sharedRows         int // upper bound on rows overlapping shared physical pages
	table              graph.TableSession
	mediaRows          map[int][]float32
	positions          buffer
	presence           deviceBuffer
}

func (s *session) Bytes() int64 {
	n := int64(s.presence.bytes)
	for _, v := range s.history {
		n += int64(v.retainedBytes())
	}
	for _, states := range [][]stateCopy{s.snapshots, s.rings} {
		for _, v := range states {
			if v.saved != nil {
				n += int64(v.bytes)
			}
		}
	}
	return n
}

func (s *session) Close() {
	s.presence.release()
	if s.positions != nil {
		C.wm_release(s.positions)
	}
	for i := range s.history {
		s.history[i].release()
	}
	for _, states := range [][]stateCopy{s.snapshots, s.rings} {
		for _, v := range states {
			if v.saved != nil {
				C.wm_release(v.saved)
			}
		}
	}
	*s = session{}
}

// The command slices are fixed after binding. Keep only the fields that
// change on session switch or KV growth, including draft and verify commands.
type historyBinding struct {
	initial, page int
	shareable     bool
	refs          []*buffer
}

func (h historyBinding) bind(ptr buffer) {
	for _, ref := range h.refs {
		*ref = ptr
	}
}

func (b *Executor) addHistory(ptr buffer, size int) int {
	b.history = append(b.history, historyBuffer{deviceBuffer: deviceBuffer{ptr: ptr, bytes: size}})
	b.bindings = append(b.bindings, historyBinding{initial: size})
	return len(b.history) - 1
}

func (b *Executor) linkHistory() map[buffer]int {
	index := make(map[buffer]int, len(b.history))
	for i, v := range b.history {
		index[v.ptr] = i
	}
	for _, list := range [][]C.wm_op{b.commands, b.verifyOps, b.draftOps} {
		for i := range list {
			op := &list[i]
			for _, ref := range []*buffer{&op.out, &op.x, &op.y, &op.weight} {
				if slot, ok := index[*ref]; ok {
					b.bindings[slot].refs = append(b.bindings[slot].refs, ref)
				}
			}
		}
	}
	return index
}

func (b *Executor) Session() graph.Session { return b.session }

func (b *Executor) NewSession() (graph.Session, error) {
	s := &session{owner: b.group, kvRows: min(kvPageRows, b.kvLimit)}
	if b.pageSize > 0 {
		s.kvRows = b.kvLimit
	}
	for _, binding := range b.bindings {
		if binding.page > 0 {
			h, err := binding.allocatePages(b.device)
			if err != nil {
				s.Close()
				return nil, err
			}
			s.kvRows = min(s.kvRows, h.bytes/(binding.initial/b.kvLimit))
			s.history = append(s.history, h)
			continue
		}
		ptr := C.wm_buffer(b.device, nil, C.size_t(binding.initial))
		if ptr == nil {
			s.Close()
			return nil, fmt.Errorf("cannot allocate %d bytes of session history on GPU", binding.initial)
		}
		s.history = append(s.history, historyBuffer{deviceBuffer: deviceBuffer{ptr: ptr, bytes: binding.initial}})
	}
	// Checkpoints are allocated lazily on first save, just as at open.
	copyLayout := func(src []stateCopy) []stateCopy {
		dst := make([]stateCopy, len(src))
		for i, v := range src {
			v.saved = nil
			dst[i] = v
		}
		return dst
	}
	s.snapshots, s.rings = copyLayout(b.snapshots), copyLayout(b.rings)
	if b.tableSource != nil {
		s.table = b.tableSource.NewSession()
	}
	return s, nil
}

func (b *Executor) BindSession(next graph.Session) {
	prev := b.positions
	b.session = next.(*session)
	for i, v := range b.history {
		b.bindings[i].bind(v.ptr)
	}
	if prev != b.positions {
		b.bindPositions()
	}
}
