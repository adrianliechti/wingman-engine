package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

type replayExecutor struct {
	graph.Executor
	replays int
}

func (r *replayExecutor) Forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	if pos > 0 && len(ids) == 1 {
		r.replays++
	}
	return r.Executor.Forward(ctx, ids, pos)
}
func (r *replayExecutor) GraphReplays() int { return r.replays }

func schedulerRequest(key string) Request {
	return Request{Messages: []Message{{Role: "user", Text: "hello"}}, Cache: CacheControl{Key: key}}
}

func waitQueued(t *testing.T, s *scheduler, n int) {
	t.Helper()
	until := time.Now().Add(3 * time.Second)
	for {
		s.mu.Lock()
		waiting := len(s.waiting)
		s.mu.Unlock()
		if waiting == n {
			return
		}
		if time.Now().After(until) {
			t.Fatalf("waiting = %d, want %d", waiting, n)
		}
		runtime.Gosched()
	}
}

func TestSchedulerInterleavedReaders(t *testing.T) {
	if _, err := Open(qFixture(t), Options{Parallel: -1}); err == nil {
		t.Fatal("negative parallelism accepted")
	}
	e := fixture(t, Options{Parallel: 2, SessionCacheBytes: 32 << 20})
	e.run = &replayExecutor{Executor: e.run}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	a, stopA := iter.Pull2(e.Generate(ctx, schedulerRequest("a")))
	defer stopA()
	b, stopB := iter.Pull2(e.Generate(ctx, schedulerRequest("b")))
	defer stopB()
	// Neither caller has to finish reading before the other makes progress.
	for _, want := range []string{"O", "K", ""} {
		for _, next := range []func() (Chunk, error, bool){a, b} {
			c, err, ok := next()
			if err != nil || !ok || c.Text != want {
				t.Fatalf("want %q, got %+v %v %v", want, c, err, ok)
			}
			if want == "" && (c.CUDAGraphReplays != 2 || c.OutputTokens != 3 || c.SessionBytes == 0 || c.CachedTokens != 0) {
				t.Fatal(c)
			}
		}
	}
	stopA()
	stopB()
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "b", true)
}

func TestSchedulerAdmission(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, SessionCacheBytes: 32 << 20})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	a, stopA := iter.Pull2(e.Generate(ctx, schedulerRequest("a")))
	defer stopA()
	if c, err, _ := a(); err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	// The same-key follow-up must wait, without taking up the spare slot.
	retry := make(chan error, 1)
	go func() {
		_, c, err := collect(e, schedulerRequest("a"))
		if err == nil && (c.CachedTokens == 0 || c.CachedTokens != c.InputTokens) {
			err = fmt.Errorf("retry lost the completed prompt: %+v", c)
		}
		retry <- err
	}()
	waitQueued(t, e.scheduler, 1)
	b, stopB := iter.Pull2(e.Generate(ctx, schedulerRequest("b")))
	defer stopB()
	if c, err, _ := b(); err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	cctx, cancelC := context.WithCancel(ctx)
	defer cancelC()
	result := make(chan error, 1)
	go func() {
		for _, err := range e.Generate(cctx, schedulerRequest("c")) {
			result <- err
			return
		}
	}()
	waitQueued(t, e.scheduler, 2)
	cancelC()
	if err := <-result; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	waitQueued(t, e.scheduler, 1)
	stopA()
	select {
	case err := <-retry:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	stopB()
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "b", true)
}

func TestSchedulerClose(t *testing.T) {
	e := fixture(t, Options{Parallel: 2})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	first, stop := iter.Pull2(e.Generate(ctx, schedulerRequest("a")))
	defer stop()
	if _, err, ok := first(); err != nil || !ok {
		t.Fatal(err)
	}
	state := e.run.Session()
	retry := make(chan error, 1)
	go func() { _, _, err := collect(e, schedulerRequest("a")); retry <- err }()
	waitQueued(t, e.scheduler, 1)
	closed := make(chan struct{})
	go func() { e.Close(); close(closed) }()
	select {
	case err := <-retry:
		if !errors.Is(err, errClosed) {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case <-closed:
		t.Fatal("closed under an active reader")
	default:
	}
	if _, _, err := collect(e, schedulerRequest("b")); !errors.Is(err, errClosed) {
		t.Fatal(err)
	}
	if c, err, _ := first(); err != nil || c.Text != "K" {
		t.Fatal(c, err)
	}
	stop()
	<-closed
	if state.Bytes() != 0 {
		t.Fatal("active history retained after close")
	}
}

func TestSchedulerAllocationFailure(t *testing.T) {
	e := fixture(t, Options{Parallel: 2})
	e.run = noSessionMemory{e.run}
	a, stop := iter.Pull2(e.Generate(context.Background(), schedulerRequest("a")))
	defer stop()
	if c, err, _ := a(); err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	if _, _, err := collect(e, schedulerRequest("b")); err == nil {
		t.Fatal("used active history despite allocation failure")
	}
	if c, err, _ := a(); err != nil || c.Text != "K" {
		t.Fatal(c, err)
	}
	stop()
	sessionRequest(t, e, "a", true)
}

// A barrier after the first token forces all sessions to exist together.
// Compare all sampled IDs, including hidden tokens, against isolated runs.
func checkParallelTokens(t *testing.T, opt Options, keys ...string) (*Engine, *Engine) {
	t.Helper()
	dir := t.TempDir()
	write := testmodel.Random
	if opt.MTP {
		write = testmodel.MTP
	}
	if err := write(dir); err != nil {
		t.Fatal(err)
	}
	open := func(opts Options) *Engine {
		e, err := Open(dir, opts)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(e.Close)
		return e
	}
	baseline := opt
	baseline.ExpertCacheBytes = 0
	ref := open(baseline)
	if len(keys) == 0 {
		keys = []string{"", "", "named"}
	}
	opt.Parallel = len(keys)
	opt.PrefillQuantum = 7
	e := open(opt)
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	gate := make(chan struct{})
	var arrived atomic.Int32
	run := func(model *Engine, r Request, joined bool) ([]int, error) {
		serial := model.scheduler == nil || model.scheduler.batchLimit == 1
		var ids []int
		for c, err := range model.generate(ctx, r, func(id int) {
			ids = append(ids, id)
			if joined && len(ids) == 1 {
				if arrived.Add(1) == int32(opt.Parallel) {
					close(gate)
				}
				select {
				case <-gate:
				case <-ctx.Done():
				}
			}
		}) {
			if err != nil {
				return ids, err
			}
			if c.Finish != "" && (c.OutputTokens != len(ids) || serial && c.BatchedTokens != 0) {
				return ids, fmt.Errorf("unexpected usage for %d sampled IDs: %+v", len(ids), c)
			}
		}
		return ids, nil
	}
	var done sync.WaitGroup
	for i, key := range keys {
		r := Request{Prompt: fmt.Sprintf("Prompt %d: test", i), MaxTokens: 8, Cache: CacheControl{Key: key}, Temperature: .75, TopK: 16, PresencePenalty: 1.5, Seed: uint64(100 + i)}
		want, err := run(ref, r, false)
		if err != nil || len(want) < 2 {
			t.Fatal(want, err)
		}
		done.Add(1)
		go func() {
			defer done.Done()
			got, err := run(e, r, true)
			if err != nil || !slices.Equal(want, got) {
				cancel()
				t.Errorf("prompt %d: got %v, want %v, err=%v", i, got, want, err)
			}
		}()
	}
	done.Wait()
	seen := map[string]bool{e.cacheKey: true}
	for _, idle := range e.sessions.idle {
		if seen[idle.cacheKey] {
			t.Fatal("duplicate cache entry", idle.cacheKey)
		}
		seen[idle.cacheKey] = true
	}
	return ref, e
}

func TestSchedulerTokens(t *testing.T) {
	checkParallelTokens(t, Options{KVBits: 4, SessionCacheBytes: 32 << 20, Checkpoints: 3})
}

func TestGPUScheduler(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	for _, mtp := range []bool{false, true} {
		checkParallelTokens(t, Options{Backend: backend, GPUSampling: true, MTP: mtp, Bits: 4, CacheDir: "-", KVBits: 8, SessionCacheBytes: 32 << 20})
	}
}

func TestGPUParallelExpertOffload(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend != "cuda" && backend != "metal" {
		t.Skip("run task test-gpu")
	}
	// Match the scheduler's prefill quantum and allow native grouping.
	// Staging the experts forces the two decodes to run individually.
	t.Setenv("WINGMAN_METAL_BATCH", "7")
	t.Setenv("WINGMAN_CUDA_BATCH", "7")
	const budget = 32 << 10
	ref, e := checkParallelTokens(t, Options{
		Backend: backend, Bits: 4, CacheDir: "-", KVBits: 8, CUDAGraphs: backend == "cuda",
		SessionCacheBytes: 32 << 20, ExpertCacheBytes: budget,
	}, "first", "second")
	want, got := ref.Metrics(), e.Metrics()
	if e.scheduler.batchLimit != 1 || got.Completed != 2 || got.DecodeBatches != 0 || got.BatchedTokens != 0 ||
		got.CUDAGraphReplays != 0 || got.InputTokens != want.InputTokens || got.OutputTokens != want.OutputTokens {
		t.Fatalf("staged usage: limit %d, completed %d, batches %d (%d tokens), tokens %d/%d, replays %d",
			e.scheduler.batchLimit, got.Completed, got.DecodeBatches, got.BatchedTokens, got.InputTokens, got.OutputTokens, got.CUDAGraphReplays)
	}
	a, b := want.ExpertCache, got.ExpertCache
	if a.DeviceBytes != a.WeightBytes || a.UploadBytes != 0 || b.WeightBytes != a.WeightBytes ||
		b.DeviceBytes <= 0 || b.DeviceBytes >= a.DeviceBytes || b.DeviceBytes > budget || b.UploadBytes == 0 {
		t.Fatalf("resident %+v, staged %+v", a, b)
	}
}

// Compare a fixed pair of independent readers with one or two active slots.
func BenchmarkScheduler(b *testing.B) {
	dir := b.TempDir()
	if err := testmodel.Write(dir); err != nil {
		b.Fatal(err)
	}
	for _, parallel := range []int{1, 2} {
		b.Run(fmt.Sprintf("parallel=%d", parallel), func(b *testing.B) {
			e, err := Open(dir, Options{Parallel: parallel, SessionCacheBytes: 32 << 20})
			if err != nil {
				b.Fatal(err)
			}
			defer e.Close()
			var requests [2]Request
			for i := range requests {
				requests[i] = schedulerRequest(fmt.Sprint(i))
				if _, _, err := collect(e, requests[i]); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			var wg sync.WaitGroup
			for _, r := range requests {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for range b.N {
						text, end, err := collect(e, r)
						if err != nil || text != "OK" || end.CachedTokens != end.InputTokens {
							b.Error(text, end, err)
							return
						}
					}
				}()
			}
			wg.Wait()
			b.StopTimer()
			b.ReportMetric(float64(b.N*6)/b.Elapsed().Seconds(), "tok/s")
		})
	}
}
