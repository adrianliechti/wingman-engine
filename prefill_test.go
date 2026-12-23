package engine

import (
	"context"
	"errors"
	"iter"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

type prefillProbe struct {
	graph.Executor
	observe func(pos, n, tail int)
}

func (p prefillProbe) Prefill(ctx context.Context, ids []int, pos, tail int) error {
	if err := p.Executor.(graph.PrefixExecutor).Prefill(ctx, ids, pos, tail); err != nil {
		return err
	}
	p.observe(pos, len(ids), tail)
	return nil
}

func (p prefillProbe) Forward(ctx context.Context, ids []int, pos int) ([]float32, error) {
	p.observe(pos, len(ids), 0)
	return p.Executor.Forward(ctx, ids, pos)
}

func TestPrefillCheckpoints(t *testing.T) {
	dir := qFixture(t)
	for _, o := range []Options{{PrefillQuantum: 1}, {Parallel: 2, PrefillQuantum: -1}} {
		if _, err := Open(dir, o); err == nil {
			t.Fatalf("accepted %+v", o)
		}
	}
	e, err := Open(dir, Options{Parallel: 2, PrefillQuantum: 7, Checkpoints: 3, CheckpointInterval: 10})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	var slicesSeen [][3]int
	e.run = prefillProbe{e.run, func(pos, n, tail int) { slicesSeen = append(slicesSeen, [3]int{pos, n, tail}) }}
	r := Request{Prompt: "abcdefghijklmnopqrstuvwxyz", MaxTokens: 1}
	if _, _, err := collect(e, r); err != nil {
		t.Fatal(err)
	}
	// The 10- and 20-token checkpoints need logits and share their
	// scheduler turns with the following prompt slice.
	want := [][3]int{{0, 7, 3}, {7, 3, 0}, {10, 4, 6}, {14, 6, 0}, {20, 1, 5}, {21, 5, 0}}
	if !slices.Equal(slicesSeen, want) {
		t.Fatalf("slices %v, want %v", slicesSeen, want)
	}
	r.Prompt = r.Prompt[:22] + "other"
	if _, c, err := collect(e, r); err != nil || c.CachedTokens != 20 {
		t.Fatal(c, err)
	}
}

func TestPrefillFairness(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, PrefillQuantum: 3})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	next, stop := iter.Pull2(e.Generate(ctx, schedulerRequest("reader")))
	defer stop()
	if c, err, _ := next(); err != nil || c.Text != "O" {
		t.Fatal(c, err)
	}
	reader := e.run.Session()
	started, resume := make(chan struct{}), make(chan struct{})
	processed, decodedAt := 0, 0
	e.run = prefillProbe{e.run, func(pos, n, tail int) {
		if e.run.Session() == reader {
			decodedAt = processed
			return
		}
		processed += n
		if pos == 0 {
			close(started)
			<-resume
		}
		// Give the consumer a chance to queue its decode even on one CPU.
		runtime.Gosched()
	}}
	done := make(chan error, 1)
	go func() { _, _, err := collect(e, schedulerRequest("prefill")); done <- err }()
	select {
	case <-started:
	case <-ctx.Done():
		close(resume)
		t.Fatal(ctx.Err())
	}
	close(resume)
	if c, err, _ := next(); err != nil || c.Text != "K" {
		t.Fatal(c, err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if decodedAt == 0 || decodedAt >= 63 {
		t.Fatalf("reader decoded after %d of 63 prompt tokens", decodedAt)
	}
}

func TestPrefillCancellation(t *testing.T) {
	e := fixture(t, Options{Parallel: 2, PrefillQuantum: 8})
	run := e.run
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.run = prefillProbe{run, func(pos, n, tail int) { cancel() }}
	var got error
	for _, err := range e.Generate(ctx, schedulerRequest("test")) {
		got = err
	}
	if !errors.Is(got, context.Canceled) || len(e.prefix) != 0 {
		t.Fatalf("partial prompt retained: %d tokens, %v", len(e.prefix), got)
	}
	e.run = run
	sessionRequest(t, e, "test", false)
}

type promptDevice struct{ graph.Executor }

func (promptDevice) PrefillBatchSize() int { return 2048 }

func TestPrefillAutomaticQuantum(t *testing.T) {
	e := fixture(t, Options{})
	for _, tc := range []struct {
		backend               string
		explicit, alone, busy int
	}{{"cuda", 0, 2048, 512}, {"metal", 0, 2048, 2048}, {"cuda", 64, 64, 64}} {
		s := newScheduler(Options{Backend: tc.backend, Parallel: 2, PrefillQuantum: tc.explicit}, promptDevice{e.run})
		for _, want := range []int{tc.alone, tc.busy} {
			if err := s.admit(context.Background(), ""); err != nil {
				t.Fatal(err)
			}
			if got := s.nextQuantum(); got != want {
				t.Fatalf("%+v: quantum %d, want %d", tc, got, want)
			}
		}
		s.leave("")
		if got := s.nextQuantum(); got != tc.alone {
			t.Fatalf("%+v: still using quantum %d", tc, got)
		}
		s.leave("")
		s.shutdown()
	}
}
