// Package cpu executes decoder graphs and encoder operations on host buffers.
package cpu

import (
	"context"
	"errors"
	"runtime"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Executor keeps the weights and scratch space for one program.
type Executor struct {
	*session
	p       *graph.Program
	layout  graph.HistoryLayout
	values  map[*graph.Buffer][]float32
	weights map[*graph.Buffer]*checkpoint.Weight
	rows    [][]float32
}

// New binds a program to the caller's activation buffers and weights.
// The caller keeps the weights and any on-demand embedding table open.
func New(p *graph.Program, values map[*graph.Buffer][]float32, weights map[*graph.Buffer]*checkpoint.Weight, limit int) *Executor {
	s := newSession(p)
	for v, pitch := range p.Pitches() {
		if p.IsHistory(v, pitch) {
			s.history[v] = values[v]
		}
	}
	b := &Executor{session: s, p: p, values: values, weights: weights, layout: p.HistoryLayout(limit)}
	width := 0
	for _, w := range weights {
		width = max(width, w.Cols)
	}
	b.rows = make([][]float32, min(12, runtime.GOMAXPROCS(0)))
	for i := range b.rows {
		b.rows[i] = make([]float32, width)
	}
	return b
}

// BindMedia installs the embeddings and rotary positions for one request.
// Call the returned function when this request ends.
func (b *Executor) BindMedia(rows map[int][]float32, positions [][3]uint32) (func(), error) {
	s := b.session
	s.mediaRows, s.positions = rows, positions
	return func() { s.mediaRows, s.positions = nil, nil }, nil
}

func resizeFloats(x []float32, size int) []float32 {
	if cap(x) < size {
		return make([]float32, size)
	}
	return x[:size]
}

func (b *Executor) parallel(count, width int, work func(lo, hi int, row []float32)) {
	n := len(b.rows)
	if count*width < 1<<18 {
		n = 1
	}
	var wg sync.WaitGroup
	for i := 1; i < n; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); work(count*i/n, count*(i+1)/n, b.rows[i][:width]) }()
	}
	work(0, count/n, b.rows[0][:width])
	wg.Wait()
}

func (b *Executor) SetVector(v *graph.Buffer, x []float32) error {
	if !v.Mutable || !v.Vector || len(x) != v.N || len(b.values[v]) != v.N {
		return errors.New("invalid mutable vector")
	}
	copy(b.values[v], x)
	return nil
}

// Forward updates the cache starting at pos and returns the requested rows.
func (b *Executor) Forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	return b.forward(ctx, ids, pos, true)
}

func (b *Executor) Prefill(ctx context.Context, ids []int, pos, tail int) error {
	_, err := b.forward(ctx, ids, pos, false)
	return err
}

func (b *Executor) forward(ctx context.Context, ids []int, pos int, logits bool) ([]float32, error) {
	p := b.p
	b.growKV(pos + len(ids))
	if (p.Config.Type == "gemma4" || p.DensePrompt) && len(ids) > 1 {
		return b.batchedPrompt(ctx, ids, pos, logits)
	}
	for i, id := range ids {
		if p.Lexical != nil {
			if err := b.table.Fetch(b.values[p.Lexical], ids[i:i+1], pos+i); err != nil {
				return nil, err
			}
		}
		end := len(p.Steps)
		if !logits || i+1 < len(ids) {
			end = p.Output
		}
		start := 0
		if row := b.mediaRows[pos+i]; row != nil {
			op := p.Steps[0]
			for j := range op.Groups {
				copy(b.values[op.Dst][j*op.Width:], row)
			}
			start = 1
			// Inkling replaces already normalized text embeddings.
			if p.Config.Type == "inkling2_loop" {
				start++
			}
		}
		for _, op := range p.Steps[start:end] {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			b.step(op, id, pos+i)
		}
	}
	return b.values[p.Steps[len(p.Steps)-1].Dst], nil
}

// Checkpoint saves or restores the recurrent state and embedding history.
func (b *Executor) Checkpoint(save bool) error {
	if b.table != nil {
		b.table.Checkpoint(save)
	}
	if b.snapshots == nil {
		b.snapshots = make(map[*graph.Buffer][]float32)
	}
	for _, op := range b.p.Steps {
		start, n := op.State()
		if n == 0 {
			continue
		}
		state := b.values[op.Dst][start : start+n]
		if save {
			b.snapshots[op.Dst] = append(b.snapshots[op.Dst][:0], state...)
		} else {
			copy(state, b.snapshots[op.Dst])
		}
	}
	return nil
}

// WindowCheckpoint saves or restores sliding KV rings and reports whether any exist.
func (b *Executor) WindowCheckpoint(save bool) bool {
	rings := b.p.SlidingKV()
	for _, v := range rings {
		if save {
			b.snapshots[v] = append(b.snapshots[v][:0], b.values[v]...)
		} else {
			copy(b.values[v], b.snapshots[v])
		}
	}
	return len(rings) > 0
}
