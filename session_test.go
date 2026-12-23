package engine

import (
	"bytes"
	"context"
	"errors"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func sessionRequest(t *testing.T, e *Engine, key string, hit bool) {
	t.Helper()
	r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, Cache: CacheControl{Key: key}}
	text, end, err := collect(e, r)
	want := 0
	if hit {
		want = end.InputTokens
	}
	if err != nil || text != "OK" || end.CachedTokens != want || end.CacheWriteTokens != end.InputTokens-want {
		t.Fatalf("session %q, hit=%v: %q %+v %v", key, hit, text, end, err)
	}
	var charge int64
	if e.sessions.budget > 0 || e.scheduler != nil {
		charge = e.session.bytes(e.run.Session())
	}
	if end.SessionBytes != charge {
		t.Fatalf("session %q costs %d bytes, reported %d", key, charge, end.SessionBytes)
	}
	var used int64
	for _, s := range e.sessions.idle {
		if s.cacheKey == key || s.state == e.run.Session() || s.size != s.bytes(s.state) {
			t.Fatalf("invalid idle session %q while serving %q", s.cacheKey, key)
		}
		used += s.size
	}
	if used != e.sessions.used || used > e.sessions.budget {
		t.Fatalf("idle bytes %d, accounted %d, budget %d", used, e.sessions.used, e.sessions.budget)
	}
}

func TestSessionBudget(t *testing.T) {
	if _, err := Open(qFixture(t), Options{SessionCacheBytes: -1}); err == nil {
		t.Fatal("negative session budget accepted")
	}
	e := fixture(t, Options{Context: 128})
	sessionRequest(t, e, "a", false)
	cost := e.bytes(e.run.Session())
	for _, budget := range []int64{0, cost - 1, cost} {
		e := fixture(t, Options{Context: 128, SessionCacheBytes: budget})
		sessionRequest(t, e, "a", false)
		first := e.run.Session()
		sessionRequest(t, e, "b", false)
		second := e.run.Session()
		if (first != second) != (budget == cost) {
			t.Fatalf("unexpected allocation for budget %d, cost %d", budget, cost)
		}
		for range 2 {
			sessionRequest(t, e, "a", budget == cost)
			sessionRequest(t, e, "b", budget == cost)
		}
		e.Close()
		if first.Bytes() != 0 || second.Bytes() != 0 || e.sessions.used != 0 {
			t.Fatal("session retained after close")
		}
	}
	// Revisit a before adding d. Only b should be evicted.
	e.sessions.budget = 2 * cost
	sessionRequest(t, e, "b", false)
	sessionRequest(t, e, "c", false)
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "d", false)
	sessionRequest(t, e, "c", true)
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "b", false)
}

func TestSessionExpiryAndBypass(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20})
	sessionRequest(t, e, "", false)
	sessionRequest(t, e, "a", false)
	sessionRequest(t, e, "b", false)
	expired := e.sessions.idle[1].state
	e.sessions.idle[1].expires = time.Now().Add(-time.Second)
	sessionRequest(t, e, "b", true)
	if expired.Bytes() != 0 {
		t.Fatal("expired history retained")
	}
	sessionRequest(t, e, "a", false)
	r := Request{Prompt: "uncached", Cache: CacheControl{Key: "b", Explicit: true}, MaxTokens: 1}
	if _, c, err := collect(e, r); err != nil || c.CachedTokens != 0 || c.CacheWriteTokens != 0 || c.SessionBytes != 0 {
		t.Fatal(c, err)
	}
	sessionRequest(t, e, "", true)
	sessionRequest(t, e, "b", false)
	sessionRequest(t, e, "a", true)
}

func TestSessionInterrupted(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20})
	sessionRequest(t, e, "a", false)
	r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, Cache: CacheControl{Key: "b"}}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var last error
	for chunk, err := range e.Generate(ctx, r) {
		last = err
		if chunk.Text != "" {
			cancel()
		}
	}
	if !errors.Is(last, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", last)
	}
	// The completed prompt is still valid, and cancellation must release
	// the shared executor for an unrelated conversation.
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "b", true)
}

func TestSessionOversize(t *testing.T) {
	e := fixture(t, Options{Context: 128})
	sessionRequest(t, e, "a", false)
	e.sessions.budget = e.bytes(e.run.Session())
	// Only the longer key puts this entry over budget. It can still
	// generate and retry in place, then make way for the parked session.
	sessionRequest(t, e, "larger", false)
	sessionRequest(t, e, "larger", true)
	large := e.run.Session()
	sessionRequest(t, e, "a", true)
	if large.Bytes() != 0 || e.sessions.used != 0 {
		t.Fatal("oversized session retained")
	}
	sessionRequest(t, e, "larger", false)
}

func TestSessionContinuation(t *testing.T) {
	e, err := Open(qFixture(t), Options{SessionCacheBytes: 1 << 20, KVBits: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	run := func(key, prompt string) ([]int, Chunk) {
		t.Helper()
		r := Request{Prompt: prompt, MaxTokens: 6, Cache: CacheControl{Key: key}}
		var tokens []int
		for chunk, err := range e.generate(context.Background(), r, func(id int) { tokens = append(tokens, id) }) {
			if err != nil {
				t.Fatal(err)
			}
			if chunk.Finish != "" {
				return tokens, chunk
			}
		}
		t.Fatal("missing terminal chunk")
		return nil, Chunk{}
	}
	const prefix = "Review the file below."
	const follow = prefix + " Which field stores the prompt?"
	_, start := run("a", prefix)
	run("b", "A different request.")
	got, resumed := run("a", follow)
	scores := slices.Clone(e.promptLogits)
	want, cold := run("cold", follow)
	if resumed.CachedTokens != start.InputTokens || cold.CachedTokens != 0 ||
		!slices.Equal(got, want) || !slices.Equal(scores, e.promptLogits) {
		t.Fatalf("resumed %v %+v, cold %v %+v", got, resumed, want, cold)
	}
}

type noSessionMemory struct{ graph.Executor }

func (noSessionMemory) NewSession() (graph.Session, error) {
	return nil, errors.New("no device memory")
}

func TestSessionAllocationFailure(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20})
	e.run = noSessionMemory{e.run}
	sessionRequest(t, e, "a", false)
	sessionRequest(t, e, "b", false)
	sessionRequest(t, e, "b", true)
	sessionRequest(t, e, "a", false)
}

func TestGPUSessions(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	e := fixture(t, Options{Backend: backend, SessionCacheBytes: 32 << 20, Context: 128})
	sessionRequest(t, e, "a", false)
	e.sessions.budget = e.bytes(e.run.Session())
	sessionRequest(t, e, "b", false)
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "c", false)
	sessionRequest(t, e, "a", true)
	sessionRequest(t, e, "b", false)
}

func withOtherSession(t *testing.T, r graph.Executor, f func()) {
	t.Helper()
	original := r.Session()
	other, err := r.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	r.BindSession(other)
	defer func() {
		r.BindSession(original)
		other.Close()
	}()
	f()
}

// Overwrite every kind of state in a second conversation before the first
// continues. Compare logits, as a stale history can still pick the same ID.
func checkSessionSwitch(t *testing.T, r graph.Executor) {
	t.Helper()
	run := func(ids []int, pos int) []float32 {
		t.Helper()
		v, err := r.Forward(context.Background(), ids, pos)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(v)
	}
	checkpoint := func(save bool) {
		t.Helper()
		if err := r.Checkpoint(save); err != nil {
			t.Fatal(err)
		}
	}
	ids := []int{3, 5, 8, 13, 21, 34, 55, 89, 12, 22, 30, 48, 64, 17, 11}
	n := len(ids)
	start := func(tail ...int) {
		run(ids, 0)
		checkpoint(true)
		run(tail, n)
	}
	start(26, 8)
	want := run([]int{9}, n+2)
	checkpoint(false)
	retry := run([]int{33, 19}, n)
	start(26, 8)
	withOtherSession(t, r, func() {
		slices.Reverse(ids)
		start(81, 7)
	})
	if !slices.Equal(want, run([]int{9}, n+2)) {
		t.Fatal("switch changed continuation logits")
	}
	checkpoint(false)
	if !slices.Equal(retry, run([]int{33, 19}, n)) {
		t.Fatal("switch changed checkpoint logits")
	}
	for _, full := range []bool{false, true} {
		ctx := context.Background()
		run(ids, 0)
		var buf bytes.Buffer
		if err := r.SaveHistory(ctx, &buf, n, full); err != nil || int64(buf.Len()) != r.HistoryBytes(n, full) {
			t.Fatal("snapshot", full, buf.Len(), err)
		}
		suffix := []int{37, 88, 13, 4, 52, 91, 1}
		want := run(suffix, n)
		run([]int{99, 89, 79}, n+len(suffix))
		restore := func() {
			if err := r.LoadHistory(ctx, &buf, ids, full); err != nil || buf.Len() != 0 {
				t.Fatal("restore", full, buf.Len(), err)
			}
			if !slices.Equal(want, run(suffix, n)) {
				t.Fatalf("restoring full=%v changed continuation logits", full)
			}
		}
		if full {
			withOtherSession(t, r, restore)
		} else {
			restore()
		}
	}
}
