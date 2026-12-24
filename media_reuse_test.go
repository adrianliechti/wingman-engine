package engine

import (
	"context"
	"errors"
	"image"
	"image/color"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

var (
	red   = color.RGBA{255, 0, 0, 255}
	blue  = color.RGBA{0, 0, 255, 255}
	green = color.RGBA{0, 255, 0, 255}
)

// One user turn per image, with fixed replies in between.
func screenshots(key string, colors ...color.RGBA) Request {
	r := Request{MaxTokens: 1, Cache: CacheControl{Key: key}}
	for i, c := range colors {
		if i > 0 {
			r.Messages = append(r.Messages, Message{Role: "assistant", Text: "OK"})
		}
		r.Messages = append(r.Messages, Message{Role: "user", Parts: []Part{{Text: "look"}, {Image: solid(c)}, {Text: "and?"}}})
	}
	return r
}

func imageStarts(t *testing.T, e *Engine, r Request) []int {
	t.Helper()
	p, err := e.prepare(context.Background(), r)
	if err != nil {
		t.Fatal(err)
	}
	var starts []int
	for _, k := range p.keys {
		starts = append(starts, k.start)
	}
	return starts
}

func TestMediaReuse(t *testing.T) { checkMediaReuse(t, "cpu") }

func TestGPUMediaReuse(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	checkMediaReuse(t, backend)
}

func checkMediaReuse(t *testing.T, backend string) {
	_, qwen := visionFixture(t)
	for _, tc := range []struct {
		name, dir string
		context   int
	}{{"recurrent", qwen, 512}, {"attention", gemmaFixture(t, false, false), 1024}} {
		t.Run(tc.name, func(t *testing.T) {
			dir := tc.dir
			o := Options{Backend: backend, Context: tc.context, CacheDir: "-", SessionCacheBytes: 64 << 20, SharedPrefix: true, Checkpoints: 3}
			e := diskEngine(t, dir, o)
			o.SharedPrefix, o.SessionCacheBytes = false, 0
			cold := diskEngine(t, dir, o)
			// Reused history must score the next token like a full replay.
			run := func(r Request) Chunk {
				t.Helper()
				_, c, err := collect(e, r)
				if err != nil {
					t.Fatal(err)
				}
				cold.resetPrefix()
				if _, _, err := collect(cold, r); err != nil {
					t.Fatal(err)
				}
				for i, want := range cold.promptLogits {
					if !(math.Abs(float64(e.promptLogits[i]-want)) < 1e-3) {
						t.Fatalf("logit %d got %g want %g", i, e.promptLogits[i], want)
					}
				}
				return c
			}
			first := run(screenshots("a", red))
			two := screenshots("a", red, blue)
			second := run(two)
			at := imageStarts(t, e, two)
			if second.CachedTokens < at[0]+64 || second.CachedTokens > first.InputTokens {
				t.Fatalf("new image reused %d of the first %d tokens", second.CachedTokens, first.InputTokens)
			}
			// Attention can branch at the image. Recurrent state only
			// exists at the end of the first prompt.
			want := at[1]
			if e.recurrent() {
				want = second.CachedTokens
			}
			if c := run(screenshots("a", red, green)); c.CachedTokens != want {
				t.Fatalf("edited second image reused %d, want %d", c.CachedTokens, want)
			}
			if c := run(screenshots("b", red, blue)); c.CachedTokens != want || c.SharedTokens != want {
				t.Fatalf("other key shared %+v, want %d", c, want)
			}
			// Far rewinds are limited by the sliding window, so edit the first
			// image of a conversation that is still short.
			run(screenshots("short", green))
			want = at[0]
			if e.recurrent() {
				want = 0
			} else if e.rewindFloor > want {
				t.Fatalf("window already starts at %d", e.rewindFloor)
			}
			if c := run(screenshots("short", blue)); c.CachedTokens != want {
				t.Fatalf("edited first image reused %d, want %d", c.CachedTokens, want)
			}
			if c := run(screenshots("other", color.RGBA{9, 9, 9, 255})); c.CachedTokens != want || c.SharedTokens != want {
				t.Fatalf("unrelated image shared %+v, want %d", c, want)
			}
		})
	}
}

func TestMediaReuseDisk(t *testing.T) {
	_, dir := visionFixture(t)
	o := Options{SessionDiskBytes: 8 << 20, SessionCacheDir: t.TempDir()}
	first := diskRequest(t, diskEngine(t, dir, o), screenshots("k", red), 0)
	// Restore into fresh engines. Only the images before the saved
	// boundary identify the snapshot.
	diskRequest(t, diskEngine(t, dir, o), screenshots("k", blue, red), 0)
	o.SessionCacheDir = t.TempDir()
	diskRequest(t, diskEngine(t, dir, o), screenshots("k", red), 0)
	r := screenshots("k", red, blue)
	e := diskEngine(t, dir, o)
	_, c, err := collect(e, r)
	if err != nil || c.CachedTokens == 0 || c.CachedTokens > first.InputTokens || c.DiskReadBytes == 0 {
		t.Fatal(c, err)
	}
}

func TestCommonPrefix(t *testing.T) {
	a, b := mediaKey{start: 3, hash: [32]byte{1}}, mediaKey{start: 7, hash: [32]byte{2}}
	other := mediaKey{start: 7, hash: [32]byte{3}}
	ids := make([]int, 10)
	for _, tc := range []struct {
		x, y []mediaKey
		want int
	}{
		{nil, nil, 10},
		{[]mediaKey{a, b}, []mediaKey{a, b}, 10},
		{[]mediaKey{a, b}, []mediaKey{a, other}, 7},
		{[]mediaKey{a, b}, []mediaKey{a}, 7},
		{nil, []mediaKey{a}, 3},
		{[]mediaKey{b}, []mediaKey{a, b}, 3},
	} {
		if n := commonPrefix(ids, ids, tc.x, tc.y); n != tc.want {
			t.Fatalf("%v %v: got %d, want %d", tc.x, tc.y, n, tc.want)
		}
	}
	if n := commonPrefix(ids, []int{0, 1}, []mediaKey{a}, []mediaKey{b}); n != 1 {
		t.Fatal(n)
	}
}

// Long prompts, schemas and rejected requests must finish their CPU work
// while another stream owns the executor.
func TestPrepareWithoutSlot(t *testing.T) {
	for _, parallel := range []int{0, 2} {
		e := fixture(t, Options{Parallel: parallel})
		if err := e.acquire(context.Background(), "generate"); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		for _, r := range []Request{
			{},
			{Messages: []Message{{Role: "user", Text: strings.Repeat("long ", 2000)}}},
			{Messages: []Message{{Role: "user", Text: "x"}}, JSONSchema: map[string]any{"type": "unknown"}},
		} {
			for _, err := range e.Generate(ctx, r) {
				if !errors.Is(err, ErrInvalidRequest) {
					t.Fatal(err)
				}
			}
		}
		cancel()
		if m := e.Metrics(); m.Failed != 3 || m.Queued != 0 || m.Active != 0 {
			t.Fatal(m)
		}
		e.release()
	}
}

type brokenImage struct{ image.Image }

func (brokenImage) At(int, int) color.Color { panic("pixels") }

func TestPreparePanic(t *testing.T) {
	_, dir := visionFixture(t)
	e := diskEngine(t, dir, Options{Parallel: 1})
	func() {
		defer func() {
			if v := recover(); v != "pixels" {
				t.Fatal(v)
			}
		}()
		collect(e, visionRequest(Part{Image: brokenImage{solid(red)}}))
	}()
	if m := e.Metrics(); m.Queued != 0 || m.Active != 0 || m.Failed != 1 {
		t.Fatal(m)
	}
	if _, _, err := collect(e, visionRequest(Part{Image: solid(red)})); err != nil {
		t.Fatal("slot was not released", err)
	}
}

// The grammar table is built lazily by whichever requests arrive first.
func TestPrepareConcurrent(t *testing.T) {
	_, dir := visionFixture(t)
	e := diskEngine(t, dir, Options{Parallel: 4})
	errs := make(chan error)
	for i := range 8 {
		go func() {
			r := visionRequest(Part{Text: "naïve e\u0301"}, Part{Image: solid(red)})
			if i%2 == 0 {
				r.JSONSchema = map[string]any{"type": "object", "additionalProperties": map[string]any{}}
			}
			p, err := e.prepare(context.Background(), r)
			if err == nil && (p.constraint == nil) != (i%2 != 0) {
				err = errors.New("missing constraint")
			}
			if err == nil && i%2 != 0 && !slices.ContainsFunc(p.ids, func(id int) bool { return id == 270 }) {
				err = errors.New("missing image")
			}
			errs <- err
		}()
	}
	for range 8 {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
}
