package gpu

import (
	"fmt"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

// ExpertCacheStats counts only the routed gate/up and down matrices. A hit
// or miss is one distinct (layer, expert) pair in a single GPU batch.
type ExpertCacheStats struct {
	WeightBytes  int64 // complete routed weights in the selected precision
	DeviceBytes  int64 // allocated GPU weight buffers, including staging
	UploadBytes  int64 // on-demand weight transfers since open
	Hits, Misses int64
}

// ExpertCounters can be read while a request is running. Keep the counters
// independent of the executor so snapshots stay available after Close.
type ExpertCounters struct {
	mu    sync.Mutex
	stats ExpertCacheStats
}

func (c *ExpertCounters) Snapshot() ExpertCacheStats {
	if c == nil {
		return ExpertCacheStats{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stats
}

func (c *ExpertCounters) record(hits, misses, bytes int) {
	c.mu.Lock()
	c.stats.Hits += int64(hits)
	c.stats.Misses += int64(misses)
	c.stats.UploadBytes += int64(bytes)
	c.mu.Unlock()
}

// A bank has space for all the experts a single layer could select during
// prefill. During decode it can retain hot experts from several layers.
type expertSlots struct {
	entries []expertSlot
	remap   []int
	pending []expertSpan
	clock   uint64
}

type expertSlot struct {
	layer, id int
	used      uint64 // zero is empty
}

type expertSpan struct {
	src, dst, count int
}

func newExpertSlots(n int) expertSlots {
	return expertSlots{
		entries: make([]expertSlot, n),
		remap:   make([]int, n),
		pending: make([]expertSpan, 0, n),
	}
}

// Rewrite only the IDs in the router's (expert, probability) pairs. Pin
// every hit before choosing any victims, including hits in later rows.
func (s *expertSlots) route(layer int, choices []float32) (hits, misses int, changed bool, err error) {
	clear(s.remap)
	s.pending = s.pending[:0]
	for i := 0; i < len(choices); i += 2 {
		x := choices[i]
		id := int(x)
		if id < 0 || id >= len(s.remap) || float32(id) != x {
			return 0, 0, false, fmt.Errorf("invalid expert %v in layer %d", x, layer)
		}
		if s.remap[id] == 0 {
			s.remap[id] = -1
			misses++
		}
	}
	s.clock++
	for i := range s.entries {
		slot := &s.entries[i]
		if slot.used != 0 && slot.layer == layer && s.remap[slot.id] < 0 {
			slot.used = s.clock
			s.remap[slot.id] = i + 1
			hits++
			misses--
		}
	}
	// Long prompts often select the entire layer. Load both banks in
	// their original order so a cold prefill needs just two bulk copies.
	if hits == 0 && misses == len(s.entries) {
		for i := range s.entries {
			s.entries[i] = expertSlot{layer, i, s.clock}
		}
		s.pending = append(s.pending, expertSpan{0, 0, misses})
		return hits, misses, false, nil
	}
	for id, dst := range s.remap {
		if dst != -1 {
			continue
		}
		victim := 0
		for i := range s.entries {
			if s.entries[i].used < s.entries[victim].used {
				victim = i
			}
		}
		s.entries[victim] = expertSlot{layer, id, s.clock}
		s.remap[id] = victim + 1
		if n := len(s.pending); n > 0 {
			last := &s.pending[n-1]
			if last.src+last.count == id && last.dst+last.count == victim {
				last.count++
				continue
			}
		}
		s.pending = append(s.pending, expertSpan{id, victim, 1})
	}
	for i := 0; i < len(choices); i += 2 {
		slot := float32(s.remap[int(choices[i])] - 1)
		changed = changed || slot != choices[i]
		choices[i] = slot
	}
	return hits, misses, changed, nil
}

// Expert rows are contiguous within each plane of the packed matrix.
// INT4 stores interleaved BF16 scale/bias pairs after the codes. INT8
// stores two FP32 planes. A source-precision matrix has only one plane.
func expertPlanes(w *checkpoint.Weight, experts int) [3]int {
	n := w.Rows * w.Cols
	switch w.Bits {
	case 4:
		return [3]int{n / 2 / experts, (len(w.Data) - n/2) / experts}
	case 8:
		meta := (len(w.Data) - n) / 2 / experts
		return [3]int{n / experts, meta, meta}
	default:
		return [3]int{len(w.Data) / experts}
	}
}
