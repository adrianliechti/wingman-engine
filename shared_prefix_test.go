package engine

import (
	"context"
	"errors"
	"fmt"
	"image/color"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func prefixRequest(t *testing.T, e *Engine, r Request, want int) Chunk {
	t.Helper()
	_, c, err := collect(e, r)
	if err != nil || c.SharedTokens != want || c.CachedTokens < want {
		t.Fatalf("%q shared %d, want %d, cached %d, err %v", r.Cache.Key, c.SharedTokens, want, c.CachedTokens, err)
	}
	return c
}

func TestSharedPrefix(t *testing.T) { checkSharedPrefix(t, "cpu") }

func TestGPUSharedPrefix(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	checkSharedPrefix(t, backend)
	checkSharedPrefixState(t, backend)
}

func checkSharedPrefix(t *testing.T, backend string) {
	dir := qFixture(t)
	const root = "review this file"
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprint(bits), func(t *testing.T) {
			opts := Options{Backend: backend, KVBits: bits, SessionCacheBytes: 32 << 20, SharedPrefix: true, PagedKV: true}
			e := diskEngine(t, dir, opts)
			r := Request{Prompt: root, MaxTokens: 6, Cache: CacheControl{Key: "agent"}}
			start := prefixRequest(t, e, r, 0)
			first := slices.Clone(e.promptLogits)
			r.Cache.Key = "review"
			same := prefixRequest(t, e, r, start.InputTokens)
			if same.CacheWriteTokens != 0 || !slices.Equal(first, e.promptLogits) {
				t.Fatal("full prompt changed")
			}
			r.Cache.Key = "subagent"
			r.Prompt += " and give feedback"
			hit := prefixRequest(t, e, r, start.InputTokens)
			got := slices.Clone(e.promptLogits)
			if hit.CacheWriteTokens != hit.InputTokens-start.InputTokens {
				t.Fatal("incorrect suffix charge")
			}
			// Compare against an ordinary same-key continuation with identical
			// batch boundaries and generation settings.
			r.Cache.Key = "agent"
			e.sharedPrefix = false
			if retry := prefixRequest(t, e, r, 0); retry.CachedTokens != start.InputTokens || !slices.Equal(got, e.promptLogits) {
				t.Fatal("fork changed suffix logits")
			}
			e.sharedPrefix = true
			r.Cache.Key = "review"
			r.Prompt = root
			if retry := prefixRequest(t, e, r, 0); retry.CachedTokens != start.InputTokens || !slices.Equal(first, e.promptLogits) {
				t.Fatal("edited donor changed its fork")
			}
			e.Close()
		})
	}
}

func TestSharedPrefixCheckpoints(t *testing.T) {
	dir := qFixture(t)
	if _, err := Open(dir, Options{SharedPrefix: true}); err == nil {
		t.Fatal("accepted sharing without an idle cache")
	}
	o := Options{SessionCacheBytes: 32 << 20, SharedPrefix: true, Checkpoints: 3, CheckpointInterval: 7}
	e := diskEngine(t, dir, o)
	const base = "abcdefghijklmnopqrstuvw"
	r := Request{Prompt: base, MaxTokens: 5, Cache: CacheControl{Key: "one"}}
	prefixRequest(t, e, r, 0)
	r.Prompt = base[:18] + "XYZ"
	r.Cache.Key = "two"
	c := prefixRequest(t, e, r, 14)
	if c.CachedTokens != 14 || c.CacheWriteTokens != c.InputTokens-14 {
		t.Fatal(c)
	}
	want := slices.Clone(e.promptLogits)
	o.SharedPrefix = false
	fresh := diskEngine(t, dir, o)
	prefixRequest(t, fresh, r, 0)
	if !slices.Equal(want, fresh.promptLogits) {
		t.Fatal("restored recurrent state changed logits")
	}
	// The newest key has only a short match. Prefer the older donor.
	r.Cache.Key = "three"
	r.Prompt = base + "!"
	prefixRequest(t, e, r, len(base))
}

func TestSharedPrefixControls(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20, SharedPrefix: true})
	r := Request{Messages: []Message{{Role: "user", Text: "abcdef"}}, Cache: CacheControl{Key: "author", Explicit: true, ThroughMessage: 1, ThroughByte: 3}}
	c := prefixRequest(t, e, r, 0)
	if c.CacheWriteTokens == 0 || c.CacheWriteTokens >= c.InputTokens {
		t.Fatal("invalid test boundary")
	}
	r.Cache = CacheControl{Key: "review"}
	prefixRequest(t, e, r, c.CacheWriteTokens)
	r.Cache = CacheControl{Key: "bypass", Explicit: true}
	if c := prefixRequest(t, e, r, 0); c.CachedTokens != 0 || c.CacheWriteTokens != 0 {
		t.Fatal("explicit bypass inherited a prefix")
	}
	r.Cache = CacheControl{Key: "bounded", Explicit: true, ThroughMessage: 1, ThroughByte: 2}
	if c := prefixRequest(t, e, r, 0); c.CachedTokens != 0 {
		t.Fatal("reused across a shorter explicit boundary")
	}
	e.expires = time.Now().Add(-time.Hour)
	for i := range e.sessions.idle {
		e.sessions.idle[i].expires = e.expires
	}
	r.Cache = CacheControl{Key: "expired"}
	if c := prefixRequest(t, e, r, 0); c.CachedTokens != 0 {
		t.Fatal("expired donor remained visible")
	}
}

func TestSharedPrefixMedia(t *testing.T) {
	_, dir := visionFixture(t)
	e := diskEngine(t, dir, Options{SessionCacheBytes: 32 << 20, SharedPrefix: true})
	prompt := func(key string, red uint8) Request {
		r := visionRequest(Part{Image: solid(color.RGBA{red, 0, 0, 255})}, Part{Text: "describe"})
		r.Cache.Key = key
		return r
	}
	first := prefixRequest(t, e, prompt("a", 17), 0)
	prefixRequest(t, e, prompt("b", 17), first.InputTokens)
	if c := prefixRequest(t, e, prompt("c", 28), 0); c.CachedTokens != 0 {
		t.Fatal("aliased unrelated images")
	}
}

type noPrefixCopy struct{ graph.Executor }

func (noPrefixCopy) CopyPrefix(context.Context, graph.PrefixSource) (int64, error) {
	return 0, errors.New("cannot copy")
}
func TestSharedPrefixFailure(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20, SharedPrefix: true})
	r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, Cache: CacheControl{Key: "one"}}
	prefixRequest(t, e, r, 0)
	e.run = noPrefixCopy{e.run}
	r.Cache.Key = "two"
	c := prefixRequest(t, e, r, 0)
	if c.CachedTokens != 0 || c.CacheWriteTokens != c.InputTokens {
		t.Fatal("failed copy counted as a hit")
	}
	if c = prefixRequest(t, e, r, 0); c.CachedTokens != c.InputTokens {
		t.Fatal("cold fallback lost its own key")
	}
}

func TestSharedPrefixState(t *testing.T) { checkSharedPrefixState(t, "cpu") }

// Compare with a matched continuation, then advance the donor past its
// sliding window. Only the prompt's state may be installed in the recipient.
func checkSharedPrefixState(t *testing.T, backend string) {
	ctx := context.Background()
	for _, dir := range []string{gemmaFixture(t, true, false), museFixture(t), inklingFixture(t)} {
		o := Options{Backend: backend, SessionCacheBytes: 32 << 20, SharedPrefix: true, KVBits: 4, PagedKV: true}
		e := diskEngine(t, dir, o)
		t.Run(e.cfg.Type, func(t *testing.T) {
			defer e.Close()
			base := []int{21, 80, 7, 15, 90, 31, 75, 66, 85, 20, 35}
			suffix := []int{2, 9, 12, 42, 33}
			advance := func(ids []int, prompt bool) []float32 {
				t.Helper()
				v, err := e.advance(ctx, ids, prompt)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(v)
			}
			e.beginSession("donor", [32]byte{}, len(base))
			advance(base, true)
			want := advance(suffix, false)
			if e.cfg.Ink == nil && e.slots > 0 && e.slots+len(e.prefix) < e.limit {
				advance(make([]int, e.slots), false)
				if !e.savedWindow {
					t.Fatal("window write did not take a checkpoint")
				}
			}
			e.endSession(time.Minute, len(base))
			ids := slices.Concat(base, suffix)
			e.beginSession("child", [32]byte{}, len(ids))
			hit, _, err := e.sharePrefix(ctx, ids)
			if err != nil || hit != len(base) {
				t.Fatal("wrong shared boundary", hit, err)
			}
			if !slices.Equal(want, advance(suffix, true)) {
				t.Fatal("changing donors changed logits")
			}
			if e.recurrent() {
				return
			}
			// Pure attention can share a shorter live text prefix without
			// requiring a checkpoint exactly at the differing token.
			e.endSession(time.Minute, len(ids))
			e.beginSession("branch", [32]byte{}, len(ids))
			edit := slices.Clone(ids)
			edit[len(edit)-1]++
			n, _, err := e.sharePrefix(ctx, edit)
			if err != nil || n != len(edit)-1 {
				t.Fatal("partial hit", n, err)
			}
			got := advance(edit[n:], true)
			e.resetPrefix()
			advance(base, true)
			advance(suffix, true)
			if local, err := e.resume(ctx, edit); err != nil || local != n {
				t.Fatal("same-key boundary", local, err)
			}
			if !slices.Equal(got, advance(edit[n:], true)) {
				t.Fatal("partial prefix changed logits")
			}
		})
	}
}
