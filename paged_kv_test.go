//go:build darwin || linux

package engine

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Increase only the fixture's context so even a packed, 32-channel KV row
// can cross a physical page boundary. Exercise real request and disk paths.
func TestPagedKV(t *testing.T) {
	dir := qFixture(t)
	path := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	config := strings.Replace(string(raw), `"max_position_embeddings":512`, `"max_position_embeddings":32768`, 1)
	if err = os.WriteFile(path, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprint(bits), func(t *testing.T) {
			opts := Options{Context: 32768, KVBits: bits, SessionCacheBytes: 8 << 20, SessionDiskBytes: 8 << 20, SessionCacheDir: t.TempDir(), Checkpoints: 2}
			open := func(paged bool) *Engine {
				t.Helper()
				o := opts
				o.PagedKV = paged
				e, err := Open(dir, o)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(e.Close)
				return e
			}
			run := func(e *Engine, key, text string) (Chunk, []float32) {
				t.Helper()
				req := Request{Prompt: text, MaxTokens: 1, Cache: CacheControl{Key: key}}
				for c, err := range e.Generate(context.Background(), req) {
					if err != nil {
						t.Fatal(err)
					}
					if c.Finish != "" {
						return c, slices.Clone(e.promptLogits)
					}
				}
				t.Fatal("missing terminal chunk")
				return Chunk{}, nil
			}
			short := "short"
			long := strings.Repeat("ask", 48)
			dense := open(false)
			full, want := run(dense, "ground-truth", long)
			dense.Close()
			e := open(true)
			start, _ := run(e, "a", short)
			before := e.run.Session().Bytes()
			if start.SessionBytes >= full.SessionBytes {
				t.Fatalf("short session %d, dense %d", start.SessionBytes, full.SessionBytes)
			}
			grown, got := run(e, "a", long)
			if !slices.Equal(got, want) || bits == 32 && e.run.Session().Bytes() <= before {
				t.Fatalf("growth changed logits or did not commit more pages, short %d, grown %d", before, e.run.Session().Bytes())
			}
			run(e, "b", "another prompt")
			hit, got := run(e, "a", long)
			if !slices.Equal(got, want) || hit.CachedTokens != full.InputTokens || hit.DiskReadBytes != 0 {
				t.Fatal("paged session not restored", hit)
			}
			run(e, "a", short)
			if e.run.Session().Bytes() != before {
				t.Fatalf("unnecessary pages after edit, short %d, now %d", before, e.run.Session().Bytes())
			}
			_, got = run(e, "a", long)
			if !slices.Equal(got, want) {
				t.Fatal("regrowth changed logits")
			}
			e.Close()
			e = open(true)
			restore, got := run(e, "ground-truth", long)
			if !slices.Equal(got, want) || restore.CachedTokens != full.InputTokens || restore.DiskReadBytes == 0 {
				t.Fatal("dense snapshot not restored", restore)
			}
			t.Logf("context %d, dense %d, paged %d at %d tokens, %d at %d", opts.Context, full.SessionBytes, start.SessionBytes, start.InputTokens, grown.SessionBytes, grown.InputTokens)
		})
	}
}
