package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
)

// Simulate an optional batched backend using the same CPU model. The
// scheduler must handle declines and possibly partial failures without
// ever replaying a row that the backend may already have advanced.
type batchProbe struct {
	graph.Executor
	sizes    []int
	decline  bool
	afterRow func() error
}

func (p *batchProbe) ForwardBatch(ctx context.Context, rows []graph.DecodeRow) (bool, error) {
	p.sizes = append(p.sizes, len(rows))
	if p.decline {
		return false, nil
	}
	defer p.BindSession(p.Session())
	for i, r := range rows {
		for _, other := range rows[:i] {
			if r.Session == other.Session || &r.Logits[0] == &other.Logits[0] {
				return true, errors.New("shared output or history")
			}
		}
		p.BindSession(r.Session)
		logits, err := p.Forward(ctx, []int{r.Token}, r.Pos)
		if err != nil {
			return true, err
		}
		copy(r.Logits, logits)
		if p.afterRow != nil {
			if err := p.afterRow(); err != nil {
				return true, err
			}
		}
	}
	return true, nil
}

type batchReader struct {
	next func() (Chunk, error, bool)
	stop func()
}

func startReader(t *testing.T, e *Engine, ctx context.Context, key string) batchReader {
	t.Helper()
	r := schedulerRequest(key)
	r.Messages[0].Text = key
	next, stop := iter.Pull2(e.Generate(ctx, r))
	t.Cleanup(stop)
	if c, err, ok := next(); !ok || c.Text != "O" || err != nil {
		t.Fatalf("initial token %q: %+v %v", key, c, err)
	}
	return batchReader{next, stop}
}

type batchResult struct {
	Chunk
	err error
}

// Hold the executor until all readers have submitted. This forces a
// complete group without requiring a particular goroutine schedule.
func stepTogether(t *testing.T, e *Engine, readers ...batchReader) []batchResult {
	t.Helper()
	out := make([]batchResult, len(readers))
	done := make(chan struct{}, len(readers))
	e.slot <- struct{}{}
	for i, r := range readers {
		go func() {
			c, err, ok := r.next()
			if !ok {
				err = errors.New("reader ended early")
			}
			out[i] = batchResult{c, err}
			done <- struct{}{}
		}()
	}
	until := time.Now().Add(3 * time.Second)
	for {
		s := e.scheduler
		s.mu.Lock()
		ready := len(s.ready)
		s.mu.Unlock()
		if ready == len(readers) {
			break
		}
		if time.Now().After(until) {
			t.Errorf("only %d/%d decode steps submitted", ready, len(readers))
			break
		}
		runtime.Gosched()
	}
	e.release()
	for range readers {
		<-done
	}
	return out
}

func checkContinuousBatch(t *testing.T, e *Engine) {
	t.Helper()
	ctx := context.Background()
	a := startReader(t, e, ctx, "a")
	b := startReader(t, e, ctx, "bb")
	slow := startReader(t, e, ctx, "slow")
	check := func(c batchResult, steps int) {
		t.Helper()
		if c.err != nil || steps == 0 && c.Text != "K" || steps > 0 && (c.Finish != EndTurn || c.BatchedTokens != steps) {
			t.Fatalf("expected %d terminal batch rows, got %+v", steps, c)
		}
	}
	// Different positions, one slow reader and a new arrival after one
	// of the original jobs exits. The last reader continues on its own.
	for _, res := range stepTogether(t, e, a, b) {
		check(res, 0)
	}
	pair := stepTogether(t, e, a, slow)
	check(pair[0], 2)
	check(pair[1], 0)
	a.stop()
	d := startReader(t, e, ctx, "later")
	triple := stepTogether(t, e, b, slow, d)
	check(triple[0], 2)
	check(triple[1], 2)
	check(triple[2], 0)
	b.stop()
	slow.stop()
	c, err, _ := d.next()
	check(batchResult{c, err}, 1)
	d.stop()
}

func TestContinuousBatch(t *testing.T) {
	e := fixture(t, Options{Parallel: 3, SessionCacheBytes: 32 << 20})
	probe := &batchProbe{Executor: e.run}
	e.run = probe
	checkContinuousBatch(t, e)
	if !slices.Equal(probe.sizes, []int{2, 2, 3}) {
		t.Fatal(probe.sizes)
	}
	if m := e.Metrics(); m.DecodeBatches != 3 || m.BatchedTokens != 7 || m.Completed != 4 {
		t.Fatal(m)
	}
}

func TestGPUContinuousBatch(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	t.Setenv("WINGMAN_METAL_BATCH", "8")
	t.Setenv("WINGMAN_CUDA_BATCH", "8")
	e := fixture(t, Options{Parallel: 3, Backend: backend, Bits: 4, CacheDir: "-", SessionCacheBytes: 32 << 20})
	checkContinuousBatch(t, e)
}

func TestGPUBatchLimit(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	t.Setenv("WINGMAN_METAL_BATCH", "2")
	t.Setenv("WINGMAN_CUDA_BATCH", "2")
	e := fixture(t, Options{Parallel: 4, Backend: backend, Bits: 4, CacheDir: "-"})
	if e.scheduler.batchLimit != 2 {
		t.Fatalf("batch limit %d, want 2", e.scheduler.batchLimit)
	}
	var readers []batchReader
	for i := range 4 {
		readers = append(readers, startReader(t, e, context.Background(), fmt.Sprint(i)))
	}
	for _, c := range stepTogether(t, e, readers...) {
		if c.Text != "K" || c.err != nil {
			t.Fatal(c)
		}
	}
	for _, c := range stepTogether(t, e, readers...) {
		if c.Finish != EndTurn || c.BatchedTokens != 2 || c.err != nil {
			t.Fatal(c)
		}
	}
}

func TestBatchLimitAndDecline(t *testing.T) {
	e := fixture(t, Options{Parallel: graph.MaxDecodeRows + 2})
	probe := &batchProbe{Executor: e.run, decline: true}
	e.run = probe
	readers := make([]batchReader, graph.MaxDecodeRows+2)
	for i := range readers {
		readers[i] = startReader(t, e, context.Background(), fmt.Sprintf("item-%d", i))
	}
	for _, c := range stepTogether(t, e, readers...) {
		if c.Text != "K" || c.err != nil {
			t.Fatal(c)
		}
	}
	for _, c := range stepTogether(t, e, readers...) {
		if c.Finish != EndTurn || c.BatchedTokens != 0 || c.err != nil {
			t.Fatal(c)
		}
	}
	if !slices.Equal(probe.sizes, []int{graph.MaxDecodeRows, 2, graph.MaxDecodeRows, 2}) {
		t.Fatal(probe.sizes)
	}
}

func TestBatchFailure(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, SessionCacheBytes: 32 << 20})
	fail := errors.New("device failure")
	probe := &batchProbe{Executor: e.run, afterRow: func() error { return fail }}
	e.run = probe
	a := startReader(t, e, context.Background(), "a")
	b := startReader(t, e, context.Background(), "b")
	for _, c := range stepTogether(t, e, a, b) {
		if !errors.Is(c.err, fail) {
			t.Fatal(c)
		}
	}
	a.stop()
	b.stop()
	for _, key := range []string{"a", "b"} {
		r := schedulerRequest(key)
		r.Messages[0].Text = key
		if text, c, err := collect(e, r); err != nil || text != "OK" || c.CachedTokens != 0 {
			t.Fatal(text, c, err)
		}
	}
}

func TestBatchPanic(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, SessionCacheBytes: 32 << 20})
	failure := errors.New("panic after advancing both histories")
	advanced := 0
	e.run = &batchProbe{Executor: e.run, afterRow: func() error {
		advanced++
		if advanced == 2 {
			panic(failure)
		}
		return nil
	}}
	readers := make([]batchReader, 2)
	for i, key := range []string{"a", "b"} {
		r := startReader(t, e, context.Background(), key)
		// Simulate a server recovering a panic at the request boundary.
		next := r.next
		r.next = func() (c Chunk, err error, ok bool) {
			defer func() {
				if v := recover(); v != nil {
					if v != failure {
						panic(v)
					}
					err, ok = failure, true
				}
			}()
			return next()
		}
		readers[i] = r
	}
	results := stepTogether(t, e, readers...)
	for _, r := range readers {
		r.stop()
	}
	got := []error{results[0].err, results[1].err}
	if !slices.Contains(got, failure) || !slices.Contains(got, errBatchInterrupted) {
		t.Fatalf("want original panic and peer failure, got %v", got)
	}
	if m := e.Metrics(); m.Failed != 2 || m.Canceled != 0 || m.Active != 0 {
		t.Fatalf("after batch panic: failed=%d canceled=%d active=%d", m.Failed, m.Canceled, m.Active)
	}
	for _, key := range []string{"a", "b"} {
		r := schedulerRequest(key)
		r.Messages[0].Text = key
		if text, c, err := collect(e, r); err != nil || text != "OK" || c.CachedTokens != 0 {
			t.Fatal(text, c, err)
		}
	}
}

type panicWindow struct{ graph.Executor }

func (panicWindow) WindowCheckpoint(bool) bool { panic("window") }

func TestBatchPanicAfterLeaderCanceled(t *testing.T) {
	e := fixture(t, Options{Parallel: 3})
	e.run = panicWindow{e.run}
	e.cfg.Gemma, e.window, e.slots = &gemma.Config{}, 2, 2
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	e.prefix = []int{44}
	leader := &generation{e: e, parked: cachedSession{session: e.session, state: e.run.Session()}, step: decodeStep{ctx: ctx}}
	peers := make([]*generation, 2)
	for i := range peers {
		s, err := e.run.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		p := cachedSession{state: s, session: session{prefix: []int{1, 2}, savedAt: 1}}
		peers[i] = &generation{e: e, parked: p, step: decodeStep{ctx: context.Background()}}
	}
	func() {
		defer func() {
			if v := recover(); v != "window" {
				t.Fatalf("window panic = %v", v)
			}
		}()
		leader.forwardBatch(&batchProbe{Executor: e.run}, []*generation{leader, peers[0], peers[1]})
	}()
	if e.run.Session() != leader.parked.state || !slices.Equal(e.prefix, []int{44}) || leader.step.err != nil {
		t.Fatal("untouched leader was invalidated or left unbound")
	}
	for _, p := range peers {
		if p.step.err != errBatchInterrupted {
			t.Fatalf("peer error = %v", p.step.err)
		}
	}
}

func TestBatchCancellation(t *testing.T) {
	e := fixture(t, Options{Parallel: 2})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	probe := &batchProbe{Executor: e.run, afterRow: func() error { cancel(); return nil }}
	e.run = probe
	a := startReader(t, e, ctx, "a")
	b := startReader(t, e, context.Background(), "b")
	pair := stepTogether(t, e, a, b)
	if !errors.Is(pair[0].err, context.Canceled) || pair[1].err != nil || pair[1].Text != "K" {
		t.Fatal(pair)
	}
	a.stop()
	if c, err, _ := b.next(); err != nil || c.Finish != EndTurn || c.BatchedTokens != 1 {
		t.Fatal(c, err)
	}
}
