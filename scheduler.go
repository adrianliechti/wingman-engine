package engine

import (
	"context"
	"errors"
	"slices"
	"sync"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

var errClosed = errors.New("engine closed")

// Admission is separate from executor ownership. A reader that stops
// pulling keeps its history and one admission, never the model workspace.
type scheduler struct {
	mu               sync.Mutex
	parallel, active int
	quantum, solo    int
	batchLimit       int
	busy             map[string]bool
	waiting          []*admission
	ready            []*generation
	closed           bool
	drained          sync.WaitGroup

	// Under Engine.slot. One history stays warm outside the idle budget
	// when no request owns it, just as in serial mode.
	hot  cachedSession
	rows [graph.MaxDecodeRows]graph.DecodeRow
}

type admission struct {
	key   string
	ready chan struct{}
	err   error
}

func newScheduler(opts Options, run graph.Executor) *scheduler {
	q, solo := opts.PrefillQuantum, opts.PrefillQuantum
	if q == 0 {
		solo = 128
		if p, ok := run.(interface{ PrefillBatchSize() int }); ok {
			solo = max(1, p.PrefillBatchSize())
		}
		q = solo
		if opts.Backend == "cuda" {
			q = min(q, 512)
		}
	}
	limit := min(opts.Parallel, graph.MaxDecodeRows)
	if b, ok := run.(interface{ DecodeBatchSize() int }); ok {
		limit = min(limit, b.DecodeBatchSize())
	}
	return &scheduler{
		parallel: opts.Parallel, quantum: q, solo: solo, batchLimit: limit, busy: make(map[string]bool),
		hot: cachedSession{state: run.Session()},
	}
}

// An uncontended GPU prefill can use one full native batch. Check again
// between batches so a newly admitted request gets a turn too.
func (s *scheduler) nextQuantum() int {
	if s.solo > s.quantum {
		s.mu.Lock()
		alone := s.active == 1
		s.mu.Unlock()
		if alone {
			return s.solo
		}
	}
	return s.quantum
}

func (s *scheduler) reserve(key string) {
	s.active++
	s.drained.Add(1)
	if key != "" {
		s.busy[key] = true
	}
}

// Nonempty cache keys order turns of the same conversation. Anonymous
// requests may run concurrently, each with an independent history.
func (s *scheduler) admit(ctx context.Context, key string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errClosed
	}
	if s.active < s.parallel && !s.busy[key] {
		s.reserve(key)
		s.mu.Unlock()
		return nil
	}
	w := &admission{key: key, ready: make(chan struct{})}
	s.waiting = append(s.waiting, w)
	s.mu.Unlock()
	select {
	case <-w.ready:
		return w.err
	case <-ctx.Done():
		s.mu.Lock()
		if i := slices.Index(s.waiting, w); i >= 0 {
			s.waiting = slices.Delete(s.waiting, i, i+1)
		} else if w.err == nil {
			// Cancellation raced a handoff. Pass the permit on.
			s.release(key)
		}
		s.mu.Unlock()
		return ctx.Err()
	}
}

func (s *scheduler) leave(key string) {
	s.mu.Lock()
	s.release(key)
	s.mu.Unlock()
}

func (s *scheduler) release(key string) {
	delete(s.busy, key)
	s.active--
	s.drained.Done()
	// FIFO among runnable conversations. A waiting follow-up must not
	// prevent an unrelated request from using an available slot.
	for i, w := range s.waiting {
		if !s.busy[w.key] {
			s.waiting = slices.Delete(s.waiting, i, i+1)
			s.reserve(w.key)
			close(w.ready)
			return
		}
	}
}

func (s *scheduler) shutdown() {
	s.mu.Lock()
	s.closed = true
	for _, w := range s.waiting {
		w.err = errClosed
		close(w.ready)
	}
	s.waiting = nil
	s.mu.Unlock()
	s.drained.Wait()
}

// A generation runs on the iterator's caller. Between turns it parks
// both the Go prefix and backend history, never borrowed logits or scratch.
type generation struct {
	e                     *Engine
	parked                cachedSession
	started, paused       bool
	promptLeft            int
	atPause, otherReplays int
	step                  decodeStep
}

func (e *Engine) bind(s cachedSession) {
	if e.run.Session() != s.state {
		e.run.BindSession(s.state)
	}
	e.session = s.session
}

func (g *generation) start(key string) error {
	e := g.e
	s := e.scheduler
	next := s.hot
	if next.state != nil {
		s.hot = cachedSession{}
	} else {
		// All previous active histories are pinned. Never recycle one,
		// even if an unrelated request cannot allocate its own history.
		next = e.sessions.take(key)
		if next.state == nil {
			var err error
			next.state, err = e.run.NewSession()
			if err != nil {
				if len(e.sessions.idle) == 0 {
					return err
				}
				next.state = e.sessions.remove(0).state
				e.sessions.evictions++
			}
		}
	}
	e.bind(next)
	g.started = true
	return nil
}

// Pause between text slices without manufacturing a cache checkpoint or
// overwriting the final projection needed by the first draw. Boundaries
// set by the caller and checkpoint interval count against the same quantum.
func (g *generation) prefill(ctx context.Context, input []int, prompt bool) ([]float32, error) {
	e := g.e
	for len(input) > 0 {
		if g.promptLeft == 0 {
			g.pause()
			g.resume()
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			g.promptLeft = e.scheduler.nextQuantum()
		}
		n := min(len(input), g.promptLeft)
		g.promptLeft -= n
		if n == len(input) {
			break
		}
		if !prompt {
			e.protectWindow(n)
		}
		var err error
		if p, ok := e.run.(graph.PrefixExecutor); ok {
			err = p.Prefill(ctx, input[:n], len(e.prefix), len(input)-n)
		} else {
			_, err = e.run.Forward(ctx, input[:n], len(e.prefix))
		}
		if err != nil {
			return nil, err
		}
		e.record(input[:n], n)
		input = input[n:]
	}
	return e.advance(ctx, input, prompt)
}

func (g *generation) finish() {
	e := g.e
	c := &e.sessions
	s := e.scheduler
	// Concurrent anonymous completions can replace the same cache entry.
	// Save only the last completed history for a key.
	if len(e.prefix) > 0 && e.cacheKey == "" {
		if prev := c.take(""); prev.state != nil {
			prev.state.Close()
		}
	}
	prev := s.hot
	s.hot = cachedSession{session: e.session, state: e.run.Session()}
	if prev.state == nil {
		return
	}
	if len(e.prefix) == 0 {
		e.bind(prev)
		s.hot.state.Close()
		s.hot = prev
		return
	}
	if c.budget > 0 && len(prev.prefix) > 0 && prev.cacheKey != e.cacheKey {
		if !time.Now().Before(prev.expires) {
			c.expirations++
		} else if prev.size = prev.bytes(prev.state); prev.size <= c.budget {
			c.makeRoom(prev.size, nil)
			c.add(prev)
			return
		} else {
			c.evictions++
		}
	}
	prev.state.Close()
}

func (g *generation) pause() {
	e := g.e
	if g.started {
		g.parked = cachedSession{session: e.session, state: e.run.Session()}
	}
	if x, ok := e.run.(interface{ GraphReplays() int }); ok {
		g.atPause = x.GraphReplays()
	}
	g.paused = true
	e.release()
}

func (g *generation) resume() {
	if !g.paused {
		return
	}
	e := g.e
	// Even a canceled iterator must reacquire the executor for cleanup.
	// Close waits for admitted generations before acquiring this slot.
	e.slot <- struct{}{}
	if x, ok := e.run.(interface{ GraphReplays() int }); ok {
		g.otherReplays += x.GraphReplays() - g.atPause
	}
	if g.started {
		e.bind(g.parked)
	}
	g.paused = false
}

func (g *generation) unlocked(yield func(Chunk, error) bool) func(Chunk, error) bool {
	return func(c Chunk, err error) bool {
		// Ordinary token delivery runs between turns. Errors and terminal
		// usage can also be delivered from inside an executor turn.
		if !g.paused {
			g.pause()
			defer g.resume()
		}
		return yield(c, err)
	}
}
