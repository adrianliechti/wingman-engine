package cpu

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kvpages"
)

type pageMapping struct {
	kvpages.Host
	stride int
}

func pageEligible(v *graph.Buffer) bool { return v.KVRows > 0 && v.N*4 > kvpages.PageSize }

// EnablePaging completes the binding for the linear histories omitted by
// the loader. Anonymous pages are committed on first write, so the CPU
// kernels can keep addressing ordinary contiguous slices.
func (b *Executor) EnablePaging() error {
	for v := range b.history {
		if v.KVRows == 0 {
			continue
		}
		if !pageEligible(v) {
			b.history[v] = make([]float32, v.N)
		} else if err := b.reserve(v); err != nil {
			return err
		}
		b.values[v] = b.history[v]
	}
	return nil
}

func (s *session) reserve(v *graph.Buffer) error {
	if v.N%v.KVRows != 0 {
		return errors.New("invalid linear KV layout")
	}
	m, err := kvpages.Reserve(v.N * 4)
	if err != nil {
		return fmt.Errorf("reserve linear KV: %w", err)
	}
	s.pages = append(s.pages, pageMapping{m, 4 * (v.N / v.KVRows)})
	s.history[v] = unsafe.Slice((*float32)(unsafe.Pointer(&m.Data[0])), v.N)
	return nil
}

func (s *session) growKV(rows int) {
	if len(s.pages) == 0 || rows <= s.pageRows {
		return
	}
	s.resize(rows)
}

func (s *session) TrimKV(rows int) {
	if rows < s.pageRows {
		s.resize(rows)
	}
}

func (s *session) resize(rows int) {
	s.pageRows = math.MaxInt
	for i := range s.pages {
		m := &s.pages[i]
		m.Resize(m.stride * rows)
		s.pageRows = min(s.pageRows, m.Used/m.stride)
	}
}
