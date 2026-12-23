package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"runtime"
	"sync"
	"testing"
	"time"
)

func TestMetricsLifecycle(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, SessionCacheBytes: 2 << 20})
	r := schedulerRequest("one")
	seq := e.Generate(context.Background(), r)
	if e.Metrics().Requests != 0 {
		t.Fatal("counted before iteration")
	}
	next, stop := iter.Pull2(seq)
	defer stop()
	if c, err, _ := next(); err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		for _, err := range e.Generate(ctx, r) {
			done <- err
			return
		}
	}()
	waitQueued(t, e.scheduler, 1)
	m := e.Metrics()
	if m.Active != 1 || m.Queued != 1 || m.Requests != 2 || m.OutputTokens != 1 || m.ActiveSessionBytes <= 0 || m.TimeToFirstToken.Count != 1 || m.QueueTime.Count != 1 {
		t.Fatal(m)
	}
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	stop()
	sessionRequest(t, e, "one", true)
	if _, _, err := collect(e, Request{}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
	m = e.Metrics()
	if m.Requests != 4 || m.Canceled != 2 || m.Failed != 1 || m.Completed != 1 || m.Active != 0 || m.Queued != 0 || m.ActiveSessionBytes != 0 {
		t.Fatal(m)
	}
	if m.InputTokens != 126 || m.OutputTokens != 4 || m.CacheWriteTokens != 63 || m.CachedTokens != 63 {
		t.Fatal(m)
	}
	if m.QueueTime.Count != 4 || m.RequestTime.Count != 4 || m.TimeToFirstToken.Count != 2 || m.RequestTime.Total < m.TimeToFirstToken.Total || m.RequestTime.Total < m.QueueTime.Total {
		t.Fatal(m)
	}
	e.Close()
	if e.Metrics() != m {
		t.Fatal("counters changed on close")
	}
}

func TestMetricsCache(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20})
	e.run = &replayExecutor{Executor: e.run}
	sessionRequest(t, e, "a", false)
	e.sessions.budget = e.bytes(e.run.Session())
	sessionRequest(t, e, "b", false)
	sessionRequest(t, e, "c", false)
	m := e.Metrics()
	if m.IdleSessions != 1 || m.IdleSessionBytes != e.sessions.budget || m.CacheEvictions != 1 || m.CacheExpirations != 0 || m.CUDAGraphReplays != 6 {
		t.Fatal(m)
	}
	e.sessions.idle[0].expires = time.Now().Add(-time.Minute)
	sessionRequest(t, e, "c", true)
	m = e.Metrics()
	if m.IdleSessions != 0 || m.IdleSessionBytes != 0 || m.CacheEvictions != 1 || m.CacheExpirations != 1 {
		t.Fatal(m)
	}
	sessionRequest(t, e, "d", false)
	e.Close()
	m = e.Metrics()
	if m.IdleSessions != 0 || m.IdleSessionBytes != 0 || m.CacheEvictions != 1 || m.CacheExpirations != 1 {
		t.Fatal(m)
	}
}

func TestMetricsSpeculation(t *testing.T) {
	e, _ := scripted(t, 2)
	_, c, err := collect(e, Request{Prompt: "X", MaxTokens: 12})
	m := e.Metrics()
	if err != nil || m.ProposedTokens == 0 || m.ProposedTokens != uint64(c.Speculation.Proposed) || m.AcceptedTokens != uint64(c.Speculation.Accepted) || m.Verifications != uint64(c.Speculation.Verifications) {
		t.Fatal(c, m, err)
	}
}

func TestMetricsHistogram(t *testing.T) {
	var e Engine
	for _, d := range []time.Duration{0, time.Millisecond, time.Millisecond + 1, 20 * time.Minute} {
		e.stats.data.QueueTime.observe(d)
	}
	first := e.Metrics().QueueTime
	if first.Count != 4 || first.Total != 20*time.Minute+2*time.Millisecond+1 || first.Buckets[0].Count != 2 || first.Buckets[len(first.Buckets)-1].Count != 3 {
		t.Fatal(first)
	}
	for i, b := range first.Buckets {
		if b.UpperBound != durationLimits[i] || i > 0 && first.Buckets[i-1].Count > b.Count {
			t.Fatal(first)
		}
	}
	if e.Metrics().QueueTime != first {
		t.Fatal("snapshot changed histogram")
	}
}

func TestMetricsConcurrent(t *testing.T) {
	e := fixture(t, Options{Parallel: 3, SessionCacheBytes: 32 << 20})
	var wg sync.WaitGroup
	for i := range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 3 {
				text, _, err := collect(e, schedulerRequest(fmt.Sprint(i)))
				if err != nil || text != "OK" {
					t.Error(text, err)
					return
				}
			}
		}()
	}
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	for {
		select {
		case <-done:
			if m := e.Metrics(); m.Active != 0 || m.Queued != 0 || m.Completed != 18 || m.OutputTokens != 54 || m.CachedTokens != 12*63 {
				t.Fatal(m)
			}
			return
		default:
			m := e.Metrics()
			if m.Active < 0 || m.Active > 3 || m.Queued < 0 || m.ActiveSessionBytes < 0 || m.IdleSessionBytes < 0 || m.InputTokens < m.CachedTokens ||
				uint64(m.Active+m.Queued)+m.Completed+m.Canceled+m.Failed != m.Requests || m.RequestTime.Count != m.Completed+m.Canceled+m.Failed || m.QueueTime.Count+uint64(m.Queued) != m.Requests {
				t.Fatal(m)
			}
			runtime.Gosched()
		}
	}
}
