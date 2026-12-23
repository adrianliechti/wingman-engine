package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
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

func TestMetricsTerminalPanic(t *testing.T) {
	e := fixture(t, Options{})
	defer func() {
		if v := recover(); v != "reader" {
			t.Fatalf("reader panic = %v", v)
		}
		if m := e.Metrics(); m.Failed != 1 || m.Completed != 0 || m.Canceled != 0 || m.Active != 0 {
			t.Fatal(m)
		}
	}()
	for c, err := range e.Generate(context.Background(), schedulerRequest("one")) {
		if err != nil {
			t.Fatal(err)
		}
		if c.Finish != "" {
			panic("reader")
		}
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

func TestMetricsSharedPrefix(t *testing.T) { checkCacheMetrics(t, Options{}) }

func TestMetricsSharedPages(t *testing.T) {
	// CPU and Metal copy prefixes. Exercise CUDA page accounting on every host.
	var e Engine
	for range 2 {
		r := e.stats.begin()
		r.admit()
		r.prompt(Chunk{InputTokens: 128, CachedTokens: 128, SharedTokens: 128, SharedKVBytes: 64 << 10}, 128<<10)
		r.finish()
	}
	if m := e.Metrics(); m.ActiveSessionBytes != 0 || m.SharedKVBytes != 128<<10 || m.SharedTokens != 256 {
		t.Fatal(m)
	}
}

func TestGPUCacheMetrics(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend != "metal" && backend != "cuda" {
		t.Skip("run task test-gpu")
	}
	// Only one of the two 30 KiB routed layers fits, forcing uploads on demand.
	checkCacheMetrics(t, Options{Backend: backend, Bits: 8, ExpertBits: 4, ExpertCacheBytes: 32 << 10, CacheDir: "-"})
}

func checkCacheMetrics(t *testing.T, o Options) {
	o.Parallel, o.SessionCacheBytes = 2, 32<<20
	o.PagedKV, o.SharedPrefix = true, true
	e := fixture(t, o)
	n := prefixRequest(t, e, schedulerRequest("source"), 0).InputTokens
	next, stop := iter.Pull2(e.Generate(context.Background(), schedulerRequest("slow")))
	defer stop()
	if c, err, ok := next(); !ok || err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	paused := e.Metrics()
	if paused.Active != 1 || paused.ActiveSessionBytes <= 0 || paused.SharedTokens != uint64(n) || paused.ExpertCache != e.ExpertCacheStats() {
		t.Fatal(paused)
	}
	// A second fork reuses the same donor. Its retry is a local cache hit.
	fork := prefixRequest(t, e, schedulerRequest("other"), n)
	prefixRequest(t, e, schedulerRequest("other"), 0)
	stop()
	m := e.Metrics()
	if m.CachedTokens != uint64(3*n) || m.SharedTokens != uint64(2*n) ||
		m.SharedKVBytes != paused.SharedKVBytes+uint64(fork.SharedKVBytes) || m.ActiveSessionBytes != 0 {
		t.Fatal(m)
	}
	if s := m.ExpertCache; o.ExpertCacheBytes > 0 {
		if s.DeviceBytes > o.ExpertCacheBytes || s.WeightBytes != 2*s.DeviceBytes || s.Misses == 0 || s.UploadBytes <= paused.ExpertCache.UploadBytes {
			t.Fatalf("expert cache before %+v after %+v", paused.ExpertCache, s)
		}
	}
	e.Close()
	if closed := e.Metrics(); closed.ExpertCache != m.ExpertCache || closed.SharedTokens != m.SharedTokens || closed.SharedKVBytes != m.SharedKVBytes {
		t.Fatal("lost cache counters on close")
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
