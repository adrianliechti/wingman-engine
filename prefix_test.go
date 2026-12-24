package engine

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Compare retries, edited replies, incremental prompts and eviction against
// rebuilding each sequence from zero. Use token IDs so random fixture outputs
// can't stop the test at EOS or introduce invalid UTF-8.
func checkPrefix(t *testing.T, e *Engine) {
	t.Helper()
	checkSessionSwitch(t, e.run)
	ctx := context.Background()
	test := func(ids []int, prompt bool) []float32 {
		t.Helper()
		v, err := e.advance(ctx, ids, prompt)
		if err != nil {
			t.Fatal(err)
		}
		if e.cfg.Muse != nil {
			e.cfg.Muse.Softcap(v)
		}
		return slices.Clone(v)
	}
	base := []int{23, 29, 37, 41, 24, 99, 55, 98, 17}
	tail := []int{23, 1, 257, 4}
	branch := append(slices.Clone(base), 42, 37, 11)
	want := test(branch, true)
	e.resetPrefix()
	saved := test(base, true)
	test(tail, false)
	if n, err := e.resume(ctx, base, nil); err != nil || n != len(base) {
		t.Fatal(n, err)
	}
	if !slices.Equal(saved, test(nil, true)) {
		t.Fatal("changed prompt logits on retry")
	}
	test(tail, false)
	n, err := e.resume(ctx, branch, nil)
	if err != nil || n != len(base) {
		t.Fatalf("unexpected shared prefix %d: %v", n, err)
	}
	got := test(branch[n:], true)
	for i, v := range want {
		if !(math.Abs(float64(v-got[i])) < 1e-3) {
			t.Fatalf("restored logit %d = %f, want %f", i, got[i], v)
		}
	}
	if e.slots == 0 || e.slots >= e.limit {
		return
	}
	e.resetPrefix()
	prompt := make([]int, min(e.slots+23, e.limit))
	for i := range prompt {
		prompt[i] = (i*19 + 37) % 251
	}
	test(prompt, true)
	edit := slices.Clone(prompt)
	edit[len(edit)-5]++
	n, err = e.resume(ctx, edit, nil)
	expected := len(edit) - 5
	if e.cfg.Ink != nil { // Editing before the saved convolution checkpoint requires replay.
		expected = 0
	}
	if err != nil || n != expected {
		t.Fatal("missed resident prefix", n, err)
	}
	got = test(edit[n:], true)
	if n, err = e.resume(ctx, edit[:12], nil); err != nil || n != 0 {
		t.Fatal("reused evicted KV", n, err)
	}
	want = test(edit, true)
	for i, v := range want {
		if !(math.Abs(float64(v-got[i])) < 1e-3) {
			t.Fatalf("ring logit %d = %f, want %f", i, got[i], v)
		}
	}
	if e.cfg.Muse == nil && e.cfg.Gemma == nil {
		return
	}
	// Fill the spare slots, then overwrite the first key needed to
	// answer the original question. Retry and change just the answer.
	e.resetPrefix()
	test(base, true)
	want = test(tail, false)
	free := e.slots - e.window + 1
	test(prompt[:free-len(tail)], false)
	if e.savedWindow || e.rewindFloor > len(base) {
		t.Fatal("saved a window before eviction")
	}
	test(prompt[:8], false)
	if !e.savedWindow || e.rewindFloor <= len(base) {
		t.Fatal("missed first ring eviction")
	}
	withOtherSession(t, e.run, func() {
		if _, err := e.run.Forward(ctx, prompt[:32], 0); err != nil {
			t.Fatal(err)
		}
		if err := e.run.Checkpoint(true); err != nil || !e.run.WindowCheckpoint(true) {
			t.Fatal("cannot checkpoint other window", err)
		}
	})
	if n, err := e.resume(ctx, append(slices.Clone(base), 31), nil); err != nil || n != len(base) {
		t.Fatal("failed to restore prompt after eviction", n, err)
	}
	if got = test(tail, false); !slices.Equal(got, want) {
		t.Fatal("restored prompt differs from a fresh pass")
	}
	test(tail, true)
	if e.savedWindow {
		t.Fatal("reused a window across different prompts")
	}
}

func TestPrefix(t *testing.T) {
	for _, dir := range []string{qFixture(t), museFixture(t)} {
		e, err := Open(dir, Options{})
		if err != nil {
			t.Fatal(err)
		}
		checkPrefix(t, e)
		e.Close()
	}
}

type windowProbe struct {
	graph.Executor
	failSave, failRestore bool
	saves, restores       int
}

func (p *windowProbe) WindowCheckpoint(save bool) bool {
	if save {
		p.saves++
		return !p.failSave
	}
	p.restores++
	return !p.failRestore
}

func TestWindowCheckpoint(t *testing.T) {
	c, err := readConfig(museFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		mode            string
		reuse, restores int
	}{
		{"retry", 64, 1},
		{"change-prompt", 0, 0},
		{"save-failed", 0, 0},
		{"restore-failed", 0, 1},
	} {
		p := &windowProbe{failSave: tc.mode == "save-failed", failRestore: tc.mode == "restore-failed"}
		e := Engine{cfg: c, run: p, session: session{savedAt: 64, prefix: make([]int, 64)}, slots: 36, window: 32}
		// A failed draft can touch more rows than it commits. Once the
		// first key is evicted, a later write cannot recover the window.
		for range 12 {
			e.protectWindow(8)
			e.record([]int{1}, 8)
		}
		ids := make([]int, 65)
		if tc.mode == "change-prompt" {
			ids[60] = 2
		}
		n, err := e.resume(context.Background(), ids, nil)
		if err != nil || n != tc.reuse || p.saves != 1 || p.restores != tc.restores {
			t.Errorf("%s reused %d tokens, %d saves, %d restores, err %v", tc.mode, n, p.saves, p.restores, err)
		}
	}
}

func benchmarkChat(t *testing.T, e *Engine, text string) {
	t.Helper()
	type result struct {
		text  string
		end   Chunk
		first time.Duration
		ids   []int
	}
	budget := 8
	if e.cfg.M5 != nil || e.cfg.Ink != nil {
		budget = 1024
	}
	run := func(messages []Message) result {
		t.Helper()
		var res result
		start := time.Now()
		req := Request{Messages: messages, MaxTokens: budget}
		for c, err := range e.generate(context.Background(), req, func(id int) { res.ids = append(res.ids, id) }) {
			if err != nil {
				t.Fatal(err)
			}
			if res.first == 0 && c.Text != "" {
				res.first = time.Since(start)
			}
			res.text += c.Text
			if c.Finish != "" {
				res.end = c
			}
		}
		if res.first == 0 || strings.TrimSpace(res.text) == "" {
			t.Fatalf("no visible output within %d tokens: %+v", budget, res.end)
		}
		return res
	}
	history := []Message{{Role: "system", Text: "Read this background and answer the user's questions briefly.\n\n" + text[:min(500, len(text))]}, {Role: "user", Text: "What is the capital of France? Reply with one word."}}
	first := run(history)
	if e.draftTokens > 0 {
		fmt.Printf("draft tokens per check: up to %d\n", e.draftTokens)
	}
	history = append(history, Message{Role: "assistant", Text: first.text}, Message{Role: "user", Text: "And Germany? One word."})
	fmt.Println("request       cached/input  cached TTFT  fresh TTFT  speedup  reply")
	var previous string
	for _, step := range []string{"follow-up", "tool result", "retry"} {
		if step == "tool result" {
			// Preserve the completed turn. Simulate a tool exchange as
			// text so this benchmark also runs without the server adapter.
			history = append(history,
				Message{Role: "assistant", Text: previous},
				Message{Role: "user", Text: "Look up which country Bern is in."},
				Message{Role: "assistant", Text: `<tool_call>
{"name":"lookup","arguments":{"city":"Bern"}}
</tool_call>`},
				Message{Role: "user", Text: "<tool_response>Bern is in Switzerland.</tool_response>\nWhich country is Bern in? One word."})
		}
		cached := run(history)
		e.resetPrefix()
		fresh := run(history)
		previous = fresh.text
		if cached.text != fresh.text || !slices.Equal(cached.ids, fresh.ids) || cached.end.Finish != fresh.end.Finish || cached.end.OutputTokens != fresh.end.OutputTokens {
			t.Fatalf("%s mismatch: cached %q, fresh %q", step, cached.text, fresh.text)
		}
		if cached.end.CachedTokens == 0 || fresh.end.CachedTokens != 0 {
			t.Fatalf("%s invalid cache counts: %+v %+v", step, cached.end, fresh.end)
		}
		fmt.Printf("%-12s %5d/%-5d %11s %11s %7.2fx  %q\n", step, cached.end.CachedTokens, cached.end.InputTokens, cached.first.Round(time.Microsecond), fresh.first.Round(time.Microsecond), float64(fresh.first)/float64(cached.first), strings.TrimSpace(cached.text))
	}
}

func TestCacheExpiryAndBoundaries(t *testing.T) {
	e := fixture(t, Options{})
	r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, Cache: CacheControl{Key: "agent-a", TTL: time.Hour}}
	check := func(want int) {
		t.Helper()
		text, end, err := collect(e, r)
		if err != nil || text != "OK" || end.CachedTokens != want {
			t.Fatal(text, end, err)
		}
	}
	check(0)
	check(63)
	e.expires = time.Now().Add(-time.Second)
	check(0)
	r.Cache.Explicit = true
	check(0)
	check(0)
	r.Cache.ThroughMessage = 1
	check(0)
	ids, _ := e.encode(r)
	n, err := e.breakpoint(r, ids)
	if err != nil || n <= 0 || n >= len(ids) {
		t.Fatal(n, err)
	}
	check(n)
	r.Cache.ThroughByte = 100
	if _, _, err := collect(e, r); err == nil {
		t.Fatal("invalid cache breakpoint accepted")
	}
	r.Cache.ThroughByte = 0
	r.Cache.ThroughMessage = 2
	if _, _, err := collect(e, r); err == nil {
		t.Fatal("invalid cache message accepted")
	}
}

func TestCacheTextBeforeToolCalls(t *testing.T) {
	e := fixture(t, Options{})
	r := Request{
		Tools: []Tool{{Name: "read"}},
		Messages: []Message{
			{Role: "user", Text: "check"},
			{Role: "assistant", Text: "checking", ToolCalls: []ToolCall{{Name: "read", Arguments: []byte(`{"path":"file"}`)}}},
			{Role: "tool", Name: "read", Text: "content"},
		},
		Cache: CacheControl{Explicit: true, ThroughMessage: 2, ThroughByte: len("checking")},
	}
	ids, err := e.encode(r)
	if err != nil {
		t.Fatal(err)
	}
	text, err := e.breakpoint(r, ids)
	if err != nil {
		t.Fatal(err)
	}
	r.Cache.ThroughByte = 0
	whole, err := e.breakpoint(r, ids)
	if err != nil || text == 0 || text >= whole || whole >= len(ids) || len(r.Messages[1].ToolCalls) != 1 {
		t.Fatalf("text %d, call %d, prompt %d, error %v", text, whole, len(ids), err)
	}
}

func TestCheckpointInterval(t *testing.T) {
	dir := qFixture(t)
	for _, bad := range []Options{{Checkpoints: -1}, {CheckpointInterval: -1}, {CheckpointInterval: 4, Checkpoints: 1}} {
		if _, err := Open(dir, bad); err == nil {
			t.Fatal("accepted invalid checkpoint options", bad)
		}
	}
	e, err := Open(dir, Options{Checkpoints: 3, CheckpointInterval: 7, SessionCacheBytes: 32 << 20, KVBits: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	run := func(key, prompt string, want int) []float32 {
		t.Helper()
		_, end, err := collect(e, Request{Prompt: prompt, Cache: CacheControl{Key: key}, MaxTokens: 3})
		if err != nil || end.CachedTokens != want || end.CacheWriteTokens != end.InputTokens-want {
			t.Fatalf("%q hit %d want %d, %+v %v", key, end.CachedTokens, want, end, err)
		}
		if len(e.points) > 3 || e.points[len(e.points)-1].at != end.InputTokens {
			t.Fatal("incorrect checkpoint boundaries")
		}
		return slices.Clone(e.promptLogits)
	}
	const base = "abcdefghijklmnopqrstuvw"
	before := run("a", base, 0)
	if len(e.points) != 3 || e.points[0].at != 14 || e.points[1].at != 21 {
		t.Fatal("expected last two interval boundaries")
	}
	if e.bytes(e.run.Session()) < e.run.Session().Bytes()+int64(3*4*len(before))+3*e.run.HistoryBytes(14, false) {
		t.Fatal("checkpoints missing from memory budget")
	}
	run("b", "other", 0)
	if !slices.Equal(before, run("a", base, 23)) {
		t.Fatal("retry logits")
	}
	edit := base[:18] + "XYZ"
	if !slices.Equal(run("a", edit, 14), run("cold", edit, 0)) {
		t.Fatal("edit logits")
	}
	run("a", base, 14) // The old 21-token branch is no longer valid.
	run("a", base[:12]+"!", 0)
}

func TestMultipleCheckpoints(t *testing.T) { checkMultipleCheckpoints(t, "cpu") }

func TestGPUMultipleCheckpoints(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	checkMultipleCheckpoints(t, backend)
}

func checkMultipleCheckpoints(t *testing.T, backend string) {
	for _, dir := range []string{qFixture(t), museFixture(t), inklingFixture(t), gemmaFixture(t, true, false)} {
		e, err := Open(dir, Options{Backend: backend, Checkpoints: 3, KVBits: 4})
		if err != nil {
			t.Fatal(err)
		}
		t.Run(e.cfg.Type, func(t *testing.T) {
			defer e.Close()
			ctx := context.Background()
			advance := func(ids []int, prompt bool) []float32 {
				t.Helper()
				v, err := e.advance(ctx, ids, prompt)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(v)
			}
			base := []int{21, 80, 7, 15, 90, 31, 75, 66, 85, 20, 35}
			suffix := []int{2, 9, 12, 42, 33}
			saved := advance(base, true)
			want := advance(suffix, false)
			e.resetPrefix()
			advance(base[:3], true)
			advance(base[3:], true)
			advance([]int{101, 102, 103, 104}, true)
			tail := make([]int, min(e.limit-15, max(20, e.slots+1)))
			for j := range tail {
				tail[j] = (13*j + 21) % 251
			}
			advance(tail, false)
			if e.slots > 0 && e.slots < e.limit && len(e.prefix) < e.limit {
				var buf bytes.Buffer
				ids := slices.Clone(e.prefix)
				if err := e.run.SaveHistory(ctx, &buf, len(ids), true); err != nil {
					t.Fatal(err)
				}
				next := []int{42}
				score, err := e.run.Forward(ctx, next, len(ids))
				if err != nil {
					t.Fatal(err)
				}
				cold := slices.Clone(score)
				withOtherSession(t, e.run, func() {
					if err := e.run.LoadHistory(ctx, &buf, ids, true); err != nil {
						t.Fatal(err)
					}
					got, err := e.run.Forward(ctx, next, len(ids))
					if err != nil || !slices.Equal(cold, got) {
						t.Fatal("wrapped ring changed after disk restore", err)
					}
				})
			}
			if n, err := e.resume(ctx, base, nil); err != nil || n != len(base) || len(e.points) != 2 {
				t.Fatal(n, err)
			}
			check := func(a, b []float32) {
				t.Helper()
				for i, v := range a {
					if !(math.Abs(float64(v-b[i])) < 1e-3) {
						t.Fatalf("restored logit %d got %g want %g", i, b[i], v)
					}
				}
			}
			check(saved, advance(nil, true))
			check(want, advance(suffix, true))
			if n, err := e.resume(ctx, base[:3], nil); err != nil || n != 3 || len(e.points) != 1 {
				t.Fatal(n, err)
			}
			check(saved, advance(base[3:], true))
		})
	}
}
