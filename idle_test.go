package engine

import (
	"context"
	"errors"
	"iter"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func waitIdle(t *testing.T, e *Engine) {
	t.Helper()
	m := e.idle
	for until := time.Now().Add(5 * time.Second); time.Now().Before(until); {
		m.mu.Lock()
		idle := m.live == nil && m.pending == nil && m.timer == nil && m.users == 0
		m.mu.Unlock()
		if idle {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("model did not unload")
}

func TestIdleEmbedReload(t *testing.T) {
	dir := clipstralFixture(t)
	if _, err := Open(dir, Options{IdleTimeout: -1}); err == nil {
		t.Fatal("accepted negative timeout")
	}
	t.Setenv("WINGMAN_MODELS", filepath.Dir(dir))
	e, err := Open(filepath.Base(dir), Options{IdleTimeout: 15 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ctx := context.Background()
	req := EmbedRequest{Inputs: []EmbeddingInput{{Image: gradientFrame(45, 38, 0)}}}
	want, err := e.Embed(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	waitIdle(t, e)
	if e.Task() != "embed" || len(e.VideoFrameIndices(9)) != 16 {
		t.Fatal("lost capabilities while unloaded")
	}
	// A missing snapshot makes the next request fail. Neither a capability
	// query nor a canceled or wrong-task request should try to reload.
	config := filepath.Join(dir, "config.json")
	if err := os.Rename(config, config+".moved"); err != nil {
		t.Fatal(err)
	}
	t.Setenv("WINGMAN_MODELS", t.TempDir())
	if _, err := e.Transcribe(ctx, TranscribeRequest{}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := e.Embed(canceled, req); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := e.Embed(ctx, req); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected reload failure: %v", err)
	}
	if err := os.Rename(config+".moved", config); err != nil {
		t.Fatal(err)
	}
	got, err := e.Embed(ctx, req)
	if err != nil || got.InputTokens != want.InputTokens || !slices.Equal(got.Embeddings[0], want.Embeddings[0]) {
		t.Fatalf("reload: %v, %v", got, err)
	}
	waitIdle(t, e)
	e.Close()
	e.Close()
	if _, err := e.Embed(ctx, req); !errors.Is(err, errClosed) {
		t.Fatalf("reopened after Close: %v", err)
	}
}

func TestIdleGeneration(t *testing.T) {
	for _, n := range []int{1, 2} {
		e := fixture(t, Options{IdleTimeout: 10 * time.Millisecond, Parallel: n, SessionCacheBytes: 1 << 20})
		req := schedulerRequest("conversation")
		ctx := context.Background()
		seq := e.Generate(ctx, req)
		waitIdle(t, e) // creating an iterator does not acquire the model
		next, stop := iter.Pull2(seq)
		if c, err, ok := next(); err != nil || !ok || c.Text != "O" {
			stop()
			t.Fatal(c, err)
		}
		time.Sleep(25 * time.Millisecond)
		m := e.idle
		m.mu.Lock()
		busy := m.users == 1 && m.live != nil && m.timer == nil && m.pending == nil
		m.mu.Unlock()
		if !busy || e.Metrics().Active != 1 {
			stop()
			t.Fatal("idle timeout fired between chunks")
		}
		for _, want := range []string{"K", ""} {
			if c, err, ok := next(); err != nil || !ok || c.Text != want {
				stop()
				t.Fatal(c, err)
			}
		}
		stop()
		waitIdle(t, e)
		if got, c, err := collect(e, req); err != nil || got != "OK" || c.CachedTokens != 0 {
			t.Fatalf("after reload: %q %+v %v", got, c, err)
		}
		waitIdle(t, e)
		stats := e.Metrics()
		if stats.Requests != 2 || stats.Completed != 2 || stats.RequestTime.Count != 2 ||
			stats.RequestTime.Buckets[len(durationLimits)-1].Count != 2 || stats.Active != 0 || stats.IdleSessions != 0 {
			t.Fatalf("metrics after restart: %+v", stats)
		}
		e.Close()
		if e.Metrics() != stats {
			t.Fatal("lost metrics on close")
		}
	}
}

func TestIdleSharedReloadAndCancellation(t *testing.T) {
	model := func() *Engine { return &Engine{slot: make(chan struct{}, 1), embedder: new(taskFixture)} }
	first := model()
	entered, unblock := make(chan struct{}), make(chan struct{})
	var loads atomic.Int32
	e := withIdle(first, 10*time.Millisecond, func() (*Engine, error) {
		if loads.Add(1) == 1 {
			close(entered)
		}
		<-unblock
		return model(), nil
	})
	waitIdle(t, e)
	if first.embedder.(*taskFixture).closes != 1 {
		t.Fatal("initial idle model not closed")
	}
	ctx, cancel := context.WithCancel(context.Background())
	call := func(ctx context.Context) error {
		_, err := e.Embed(ctx, EmbedRequest{})
		return err
	}
	done := make(chan error, 1)
	go func() { done <- call(ctx) }()
	<-entered
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("canceled waiter blocked on reload")
	}
	var users sync.WaitGroup
	for range 8 {
		users.Add(1)
		go func() {
			defer users.Done()
			if err := call(context.Background()); err != nil {
				t.Error(err)
			}
		}()
	}
	close(unblock)
	users.Wait()
	e.Close()
	if loads.Load() != 1 {
		t.Fatalf("reloaded %d times", loads.Load())
	}
}

func TestIdleCloseDuringReload(t *testing.T) {
	active := &taskFixture{}
	entered, unblock := make(chan struct{}), make(chan struct{})
	e := withIdle(&Engine{slot: make(chan struct{}, 1), transcriber: liveFixture{new(taskFixture)}}, time.Millisecond, func() (*Engine, error) {
		close(entered)
		<-unblock
		return &Engine{slot: make(chan struct{}, 1), transcriber: liveFixture{active}}, nil
	})
	waitIdle(t, e)
	if !e.StreamsTranscription() {
		t.Fatal("lost streaming capability")
	}
	result := make(chan error, 1)
	go func() {
		_, err := e.Transcribe(context.Background(), TranscribeRequest{})
		result <- err
	}()
	<-entered
	var closers sync.WaitGroup
	for range 3 {
		closers.Add(1)
		go func() {
			defer closers.Done()
			e.Close()
		}()
	}
	for {
		e.idle.mu.Lock()
		closed := e.idle.closed
		e.idle.mu.Unlock()
		if closed {
			break
		}
		time.Sleep(time.Millisecond)
	}
	close(unblock)
	closers.Wait()
	if err := <-result; !errors.Is(err, errClosed) || active.closes != 1 {
		t.Fatalf("closed during reload: %v, closes %d", err, active.closes)
	}
}
