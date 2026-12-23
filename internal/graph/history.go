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
	window             int
	mutable, recurrent bool
}

func (p *Program) HistoryLayout(limit int) HistoryLayout {
	pitch := p.Pitches()
	// Spare ring slots can hold a discarded continuation. A disk snapshot
	// must only contain the visible prompt. A bidirectional assistant can
	// see a full preceding window before it injects its own block.
	windows := make(map[*Buffer]int)
	readers := func(ops []Step) {
		for _, op := range ops {
			if (op.Kind == "score" || op.Kind == "mix") && op.Slots > 0 && op.Window > 0 {
				n := op.Window - 1
				if op.Bidirectional {
					n++
				}
				windows[op.Y] = max(windows[op.Y], n)
			}
		}
	}
	readers(p.Steps)
	if p.Draft != nil {
		readers(p.Draft.Steps)
	}
	var layout HistoryLayout
	seen := make(map[*Buffer]bool)
	for _, op := range p.Steps {
		v := op.Dst
		if seen[v] || !p.IsHistory(v, pitch[v]) {
			continue
		}
		r := HistoryRegion{Buffer: v, group: 1}
		if start, size := op.State(); size != 0 {
			r.Offset, r.width, r.rows, r.mutable, r.recurrent = start, size, 1, true, true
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
			if r.mutable {
				r.window = windows[v]
			}
		} else {
			continue
		}
		seen[v] = true
		layout = append(layout, r)
	}
	return layout
}

func (r HistoryRegion) span(tokens int, full bool) (start, words int) {
	if !full && !r.mutable {
		return 0, 0
	}
	if full && r.window > 0 && tokens > r.window {
		return (tokens - r.window) % r.rows * r.width, r.window * r.width
	}
	return 0, min(r.rows, tokens/r.group) * r.width
}

func (h HistoryLayout) Bytes(tokens int, full bool) int64 {
	var n int64
	for _, r := range h {
		_, words := r.span(tokens, full)
		n += int64(words) * 4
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
		start, words := r.span(tokens, full)
		for words > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			data := scratch[:min(len(scratch), 4*words, 4*(r.width*r.rows-start))]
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
			words -= len(data) / 4
			start = (start + len(data)/4) % (r.width * r.rows)
		}
	}
	return nil
}

// PrefixSource selects a reusable prompt in an idle session. External
// means the caller will restore mutable state from a host checkpoint.
type PrefixSource struct {
	Session               Session
	Tokens                []int
	External, SavedWindow bool
}

// CopyPrefix visits only valid rows. Recurrent data always comes from the
// prompt checkpoint. A sliding window can still be live after decoding, or
// it may need the copy taken just before the first overwrite.
func (h HistoryLayout) CopyPrefix(ctx context.Context, p PrefixSource, move func(r HistoryRegion, offset, words int, saved bool) error) error {
	for _, r := range h {
		if r.mutable && p.External {
			continue
		}
		saved := r.recurrent || r.mutable && p.SavedWindow
		start, words := r.span(len(p.Tokens), true)
		for words > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			n := min(words, r.rows*r.width-start)
			if err := move(r, r.Offset+start, n, saved); err != nil {
				return err
			}
			words -= n
			start = 0
		}
	}
	return ctx.Err()
}
