package graph

import (
	"context"
	"fmt"
	"io"
)

// HistoryLayout lists live target history in graph order. Predictor scratch,
// speculative undo rows and activation padding are never part of a snapshot.
// Predictors can rebuild their own caches from the saved target taps.
type HistoryLayout []HistoryRegion

type HistoryRegion struct {
	Buffer             *Buffer
	Slot, Offset       int // device binding and offset in 32-bit words
	width, rows, group int
	mutable            bool
}

func (p *Program) HistoryLayout(limit int) HistoryLayout {
	pitch := p.Pitches()
	var layout HistoryLayout
	seen := make(map[*Buffer]bool)
	for _, op := range p.Steps {
		v := op.Dst
		if seen[v] || !p.IsHistory(v, pitch[v]) {
			continue
		}
		r := HistoryRegion{Buffer: v, group: 1}
		if start, size := op.State(); size != 0 {
			r.Offset, r.width, r.rows, r.mutable = start, size, 1, true
			if op.Kind == "conv" || op.Kind == "ik_conv" {
				r.width, r.rows = op.Width, size/op.Width
			}
		} else if pitch[v] == 0 && op.Stride != 0 {
			r.width = op.Stride
			if op.Kind == "pack_kv" {
				r.width = op.Stride / 32 * (op.KVBits + 1)
			}
			if op.Kind == "rope4" && op.Aux == 4 {
				// The sparse index contains only completed four-token groups.
				r.group = 4
			}
			r.rows = v.N / r.width
			r.mutable = op.Slots > 0 && (limit == 0 || op.Slots < limit)
		} else {
			continue
		}
		seen[v] = true
		layout = append(layout, r)
	}
	return layout
}

func (r HistoryRegion) words(tokens int, full bool) int {
	if !full && !r.mutable {
		return 0
	}
	return min(r.rows, tokens/r.group) * r.width
}

func (h HistoryLayout) Bytes(tokens int, full bool) int64 {
	var n int64
	for _, r := range h {
		n += int64(r.words(tokens, full)) * 4
	}
	return n
}

// Transfer streams the live portion of each region with bounded staging
// memory. A non-nil reader restores, a writer saves.
func (h HistoryLayout) Transfer(ctx context.Context, tokens int, full bool, src io.Reader, dst io.Writer,
	move func(HistoryRegion, int, []byte, bool) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	scratch := make([]byte, min(h.Bytes(tokens, full), 1<<20))
	for _, r := range h {
		words := r.words(tokens, full)
		for start := 0; start < words; {
			if err := ctx.Err(); err != nil {
				return err
			}
			data := scratch[:min(len(scratch), 4*(words-start))]
			if src != nil {
				if _, err := io.ReadFull(src, data); err != nil {
					return err
				}
			}
			if err := move(r, r.Offset+start, data, src != nil); err != nil {
				return fmt.Errorf("transfer decoder history: %w", err)
			}
			if dst != nil {
				if n, err := dst.Write(data); err != nil {
					return err
				} else if n != len(data) {
					return io.ErrShortWrite
				}
			}
			start += len(data) / 4
		}
	}
	return nil
}
