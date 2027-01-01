package engine

import (
	"context"
	"errors"
	"sync"
	"time"
)

// A timed handle owns at most one live engine. Count whole requests, not
// executor turns: a queued generation or a paused iterator still needs its
// model, even when the scheduler has handed the workspace to another reader.
type idleModel struct {
	open    func() (*Engine, error)
	timeout time.Duration

	mu      sync.Mutex
	live    *Engine
	timer   *time.Timer
	users   int
	pending *transition
	last    Metrics
	closed  bool
	drained chan struct{}
	once    sync.Once
}

type transition struct {
	done chan struct{}
	err  error
}

func withIdle(first *Engine, timeout time.Duration, reopen func() (*Engine, error)) *Engine {
	// The task interfaces retain their type after Close. They are used only
	// for capability queries, including stateless video frame selection.
	m := &idleModel{live: first, timeout: timeout}
	e := &Engine{idle: m, cfg: first.cfg, embedder: first.embedder, reranker: first.reranker,
		decider: first.decider, synthesizer: first.synthesizer, transcriber: first.transcriber}
	m.open = func() (*Engine, error) {
		next, err := reopen()
		if err == nil && (next.Task() != e.Task() || next.cfg.Type != e.cfg.Type) {
			next.Close()
			return nil, errors.New("model architecture changed during idle unload")
		}
		return next, err
	}
	m.mu.Lock()
	m.arm()
	m.mu.Unlock()
	return e
}

// arm runs with mu held. An expired callback may already be waiting on mu
// when a request stops the timer, so identify the exact timer it belongs to.
func (m *idleModel) arm() {
	var timer *time.Timer
	timer = time.AfterFunc(m.timeout, func() {
		m.mu.Lock()
		if m.timer != timer {
			m.mu.Unlock()
			return
		}
		m.timer = nil
		m.pending = &transition{done: make(chan struct{})}
		live := m.live
		m.mu.Unlock()

		live.Close()

		m.mu.Lock()
		m.last = m.snapshotLocked()
		m.live = nil
		close(m.pending.done)
		m.pending = nil
		m.mu.Unlock()
	})
	m.timer = timer
}

func (m *idleModel) stopTimer() {
	if m.timer != nil {
		m.timer.Stop()
		m.timer = nil
	}
}

func (m *idleModel) retain(ctx context.Context) (*Engine, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stopTimer()
	m.users++
	for {
		if err := ctx.Err(); err != nil {
			m.drop()
			return nil, err
		}
		if m.closed {
			m.drop()
			return nil, errClosed
		}
		if m.pending == nil {
			if m.live != nil {
				return m.live, nil
			}
			m.pending = &transition{done: make(chan struct{})}
			go m.reload()
		}
		wait := m.pending
		m.mu.Unlock()
		select {
		case <-wait.done:
		case <-ctx.Done():
		}
		m.mu.Lock()
		if wait.err != nil {
			m.drop()
			return nil, wait.err
		}
	}
}

// A load is shared. Canceling one waiter must neither block it on disk I/O
// nor make other waiters pay for another load.
func (m *idleModel) reload() {
	next, err := m.open()
	m.mu.Lock()
	defer m.mu.Unlock()
	if err == nil {
		next.stats.data = m.last
		next.stats.data.CUDAGraphReplays = 0
		next.sessions.evictions, next.sessions.expirations = m.last.CacheEvictions, m.last.CacheExpirations
		m.live = next
		if m.users == 0 && !m.closed {
			m.arm()
		}
	}
	m.pending.err = err
	close(m.pending.done)
	m.pending = nil
}

func (m *idleModel) release() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.drop()
}

func (m *idleModel) drop() {
	m.users--
	if m.users == 0 {
		if m.drained != nil {
			close(m.drained)
			m.drained = nil
		} else if !m.closed && m.pending == nil && m.live != nil {
			m.arm()
		}
	}
}

func (m *idleModel) close() {
	m.once.Do(func() {
		m.mu.Lock()
		m.closed = true
		m.stopTimer()
		if p := m.pending; p != nil {
			m.mu.Unlock()
			<-p.done
			m.mu.Lock()
		}
		live := m.live
		m.mu.Unlock()
		if live != nil {
			// Shut down scheduler admission before waiting for its readers.
			live.Close()
		}
		m.mu.Lock()
		if m.users > 0 {
			m.drained = make(chan struct{})
			wait := m.drained
			m.mu.Unlock()
			<-wait
			m.mu.Lock()
		}
		m.last = m.snapshotLocked()
		m.live = nil
		m.mu.Unlock()
	})
}

func (m *idleModel) snapshotLocked() Metrics {
	if m.live == nil {
		return m.last
	}
	// Generation counters continue from the previous load. Native counters
	// belong to a single executor and must be added separately.
	now := m.live.snapshot()
	now.CUDAGraphReplays += m.last.CUDAGraphReplays
	now.ExpertCache.UploadBytes += m.last.ExpertCache.UploadBytes
	now.ExpertCache.Hits += m.last.ExpertCache.Hits
	now.ExpertCache.Misses += m.last.ExpertCache.Misses
	return now
}

// Reject a wrong operation before it can bring a large model back into memory.
func (e *Engine) retain(ctx context.Context, task string) (*Engine, error) {
	if err := e.accepts(ctx, task); err != nil {
		return nil, err
	}
	return e.idle.retain(ctx)
}

func (e *Engine) acquireTask(ctx context.Context, task string) (*Engine, error) {
	if e.idle == nil {
		return e, e.acquire(ctx, task)
	}
	live, err := e.retain(ctx, task)
	if err != nil {
		return nil, err
	}
	if err := live.acquire(ctx, task); err != nil {
		e.idle.release()
		return nil, err
	}
	return live, nil
}

func (e *Engine) releaseTask(live *Engine) {
	live.release()
	if e.idle != nil {
		e.idle.release()
	}
}
