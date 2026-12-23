package engine

import (
	"context"
	"errors"
	"runtime"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

var errBatchInterrupted = errors.New("batched decode interrupted")

type decodeStep struct {
	ctx     context.Context
	token   int
	logits  []float32
	handled bool
	err     error
}

// Publish the next token only after its reader has asked for more output.
// Each request owns at most one pending step. The first to acquire the
// executor can advance several ready histories in a single dispatch.
func (g *generation) resumeDecode(ctx context.Context, run graph.BatchExecutor, input []int) ([]float32, error) {
	s := g.e.scheduler
	s.mu.Lock()
	if s.active == 1 {
		s.mu.Unlock()
		g.resume()
		return nil, nil
	}
	g.step = decodeStep{ctx: ctx, token: input[0], logits: g.step.logits}
	s.ready = append(s.ready, g)
	s.mu.Unlock()

	g.resume()
	var group [graph.MaxDecodeRows]*generation
	if n := s.collect(g, group[:s.batchLimit]); n > 1 {
		g.forwardBatch(run, group[:n])
	}
	// If another caller dispatched our row, its result was published
	// under the same engine slot we just acquired.
	if g.step.err != nil || !g.step.handled {
		return nil, g.step.err
	}
	g.e.record(input, 1)
	return g.step.logits, nil
}

func (s *scheduler) collect(leader *generation, group []*generation) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	i := slices.Index(s.ready, leader)
	if i < 0 {
		return 0
	}
	if len(s.ready) < min(len(group), s.active) {
		// Give runnable readers a chance to return from their callbacks.
		// Only this slot owner can drain the queue. No timer or barrier
		// waits for a slow client, a prefill or an incompatible request.
		s.mu.Unlock()
		runtime.Gosched()
		s.mu.Lock()
	}
	s.ready[0], s.ready[i] = s.ready[i], s.ready[0]
	n := copy(group, s.ready)
	s.ready = slices.Delete(s.ready, 0, n)
	return n
}

func (g *generation) forwardBatch(run graph.BatchExecutor, group []*generation) {
	e := g.e
	live := slices.DeleteFunc(group, func(t *generation) bool { return t.step.ctx.Err() != nil })
	if len(live) < 2 {
		return
	}
	rows := e.scheduler.rows[:len(live)]
	// If a checkpoint or dispatch panics, a peer may already have
	// advanced. Publish a failure before the leader releases the slot.
	// Let the panic continue through the leader's normal iterator cleanup.
	completed := false
	defer func() {
		clear(rows)
		if completed {
			return
		}
		for _, t := range live {
			t.step.err = errBatchInterrupted
		}
		e.bind(g.parked)
		if slices.Contains(live, g) {
			// Peers invalidate their own prefix on resumption. A canceled
			// leader may have been filtered out before any state changed.
			e.resetPrefix()
		}
	}()
	for i, t := range live {
		if e.slots > 0 {
			// Preserve a sliding checkpoint before a batch can overwrite it.
			e.bind(t.parked)
			e.protectWindow(1)
			t.parked.session = e.session
		}
		if t.step.logits == nil {
			t.step.logits = make([]float32, e.cfg.Vocab)
		}
		rows[i] = graph.DecodeRow{Session: t.parked.state, Token: t.step.token, Pos: len(t.parked.prefix), Logits: t.step.logits}
	}
	if e.slots > 0 {
		e.bind(g.parked)
	}
	// One caller's cancellation must not invalidate another's step.
	// The iterator checks cancellation again before exposing its token.
	handled, err := run.ForwardBatch(context.Background(), rows)
	if handled && err == nil {
		e.stats.batch(len(rows))
	}
	for _, t := range live {
		t.step.handled, t.step.err = handled, err
	}
	completed = true
}
