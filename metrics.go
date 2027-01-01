package engine

import (
	"context"
	"errors"
	"sync"
	"time"
)

// Metrics is a point-in-time snapshot of generation activity for one
// engine. Counters are cumulative across requests and remain available
// after Close. Active and queued include iterators that started running.
// SharedTokens is included in CachedTokens. SharedKVBytes counts CUDA
// pages at each cross-key reuse, even when multiple requests map a page.
type Metrics struct {
	Requests, Completed, Canceled, Failed                           uint64
	Active, Queued                                                  int
	InputTokens, CachedTokens, CacheWriteTokens, OutputTokens       uint64
	SharedTokens, SharedKVBytes                                     uint64
	DecodeBatches, BatchedTokens                                    uint64
	CUDAGraphReplays, ProposedTokens, AcceptedTokens, Verifications uint64
	ExpertCache                                                     ExpertCacheStats
	DiskReadBytes, DiskWriteBytes                                   uint64
	CacheEvictions, CacheExpirations                                uint64
	IdleSessions                                                    int
	ActiveSessionBytes, IdleSessionBytes                            int64
	QueueTime, TimeToFirstToken, RequestTime                        DurationHistogram
}

// DurationHistogram contains cumulative counts up to and including each
// upper bound. Count also includes observations beyond the largest bound.
type DurationHistogram struct {
	Count   uint64
	Total   time.Duration
	Buckets [len(durationLimits)]struct {
		UpperBound time.Duration
		Count      uint64
	}
}

var durationLimits = [...]time.Duration{
	time.Millisecond, 5 * time.Millisecond, 10 * time.Millisecond,
	25 * time.Millisecond, 50 * time.Millisecond, 100 * time.Millisecond,
	250 * time.Millisecond, 500 * time.Millisecond, time.Second,
	2500 * time.Millisecond, 5 * time.Second, 10 * time.Second,
	30 * time.Second, time.Minute, 2 * time.Minute, 5 * time.Minute, 10 * time.Minute,
}

func (h *DurationHistogram) observe(d time.Duration) {
	h.Count++
	h.Total += d
	// Update just one bucket on the hot path. Only snapshots need
	// cumulative bucket counts and upper bounds.
	for i, limit := range durationLimits {
		if d <= limit {
			h.Buckets[i].Count++
			break
		}
	}
}

// Metrics never takes the executor slot or waits for a reader or GPU.
func (e *Engine) Metrics() Metrics {
	m := e.snapshot()
	for _, h := range []*DurationHistogram{&m.QueueTime, &m.TimeToFirstToken, &m.RequestTime} {
		var total uint64
		for i, d := range durationLimits {
			total += h.Buckets[i].Count
			h.Buckets[i].UpperBound = d
			h.Buckets[i].Count = total
		}
	}
	return m
}

// Keep the raw per-bucket counts across idle unloads. Metrics converts a
// copy to cumulative counts at read time.
func (e *Engine) snapshot() Metrics {
	if e.idle != nil {
		e.idle.mu.Lock()
		defer e.idle.mu.Unlock()
		return e.idle.snapshotLocked()
	}
	e.stats.mu.Lock()
	m := e.stats.data
	e.stats.mu.Unlock()
	m.ExpertCache = e.ExpertCacheStats()
	return m
}

type statistics struct {
	mu   sync.Mutex
	data Metrics
}

type requestMetrics struct {
	stats             *statistics
	start             time.Time
	active, completed bool
	finished          bool
	err               error
	bytes             int64
}

func (s *statistics) begin() requestMetrics {
	r := requestMetrics{stats: s, start: time.Now()}
	s.mu.Lock()
	s.data.Requests++
	s.data.Queued++
	s.mu.Unlock()
	return r
}

func (r *requestMetrics) admit() {
	r.active = true
	elapsed := time.Since(r.start)
	s := r.stats
	s.mu.Lock()
	s.data.Queued--
	s.data.Active++
	s.data.QueueTime.observe(elapsed)
	s.mu.Unlock()
}

func (r *requestMetrics) prompt(c Chunk, bytes int64) {
	r.bytes = bytes
	s := r.stats
	s.mu.Lock()
	s.data.ActiveSessionBytes += bytes
	s.data.InputTokens += uint64(c.InputTokens)
	s.data.CachedTokens += uint64(c.CachedTokens)
	s.data.CacheWriteTokens += uint64(c.CacheWriteTokens)
	s.data.SharedTokens += uint64(c.SharedTokens)
	s.data.SharedKVBytes += uint64(c.SharedKVBytes)
	s.data.DiskReadBytes += uint64(c.DiskReadBytes)
	s.data.DiskWriteBytes += uint64(c.DiskWriteBytes)
	s.mu.Unlock()
}

func (r *requestMetrics) token(first bool) {
	s := r.stats
	s.mu.Lock()
	if first {
		s.data.TimeToFirstToken.observe(time.Since(r.start))
	}
	s.data.OutputTokens++
	s.mu.Unlock()
}

func (r *requestMetrics) finish() {
	if r.finished {
		return
	}
	r.finished = true
	elapsed := time.Since(r.start)
	canceled := errors.Is(r.err, context.Canceled) || errors.Is(r.err, context.DeadlineExceeded)
	s := r.stats
	s.mu.Lock()
	if r.active {
		s.data.Active--
		s.data.ActiveSessionBytes -= r.bytes
	} else {
		s.data.Queued--
		s.data.QueueTime.observe(elapsed)
	}
	switch {
	case r.completed:
		s.data.Completed++
	case canceled:
		s.data.Canceled++
	default:
		// Includes panics that unwind before reporting an error.
		s.data.Failed++
	}
	s.data.RequestTime.observe(elapsed)
	s.mu.Unlock()
}

func (s *statistics) batch(rows int) {
	s.mu.Lock()
	s.data.DecodeBatches++
	s.data.BatchedTokens += uint64(rows)
	s.mu.Unlock()
}

func (s *statistics) speculation(c Speculation) {
	s.mu.Lock()
	s.data.ProposedTokens += uint64(c.Proposed)
	s.data.AcceptedTokens += uint64(c.Accepted)
	s.data.Verifications += uint64(c.Verifications)
	s.mu.Unlock()
}

// Publish changes under the executor slot. Scrapes only read the copy.
func (e *Engine) publishCache() {
	var replays int
	if x, ok := e.run.(interface{ GraphReplays() int }); ok {
		replays = x.GraphReplays()
	}
	c, s := &e.sessions, &e.stats
	s.mu.Lock()
	s.data.IdleSessions = len(c.idle)
	s.data.IdleSessionBytes = c.used
	s.data.CacheEvictions = c.evictions
	s.data.CacheExpirations = c.expirations
	s.data.CUDAGraphReplays = uint64(replays)
	s.mu.Unlock()
}
