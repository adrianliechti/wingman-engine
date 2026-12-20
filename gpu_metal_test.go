//go:build darwin && cgo && !kerneltest

package engine

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

// Cross the allocation boundary either while writing a provisional draft
// row or during verification. Replay with the already grown buffers.
func TestGPUCacheGrowth(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != "metal" {
		t.Skip("run task test-gpu on Apple silicon")
	}
	dir := t.TempDir()
	if err := testmodel.MTP(dir); err != nil {
		t.Fatal(err)
	}
	c, err := readConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	snap, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	const limit = kvPageRows + 11
	ctx := context.Background()
	ids := make([]int, kvPageRows-1)
	for i := range ids {
		ids[i] = 1 + i%127
	}
	for _, tc := range []struct{ bits, guesses int }{
		{32, 1}, {8, 1}, {4, 1}, // grow during verification
		{8, 2}, {4, 3}, // grow during drafting
	} {
		bits := tc.bits
		t.Run(fmt.Sprintf("kv%d-draft%d", bits, tc.guesses), func(t *testing.T) {
			p, err := c.Q4.PlanMTP(c.Config, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			r, err := newGPU(p, Options{Backend: "metal", Bits: 4, KVBits: bits, Context: limit, MTP: true})
			if err != nil {
				t.Fatal(err)
			}
			defer r.close()
			b := r.(*nativeGPU)
			// Two K/V pairs plus the target's pre-mixer history.
			if b.kvRows != kvPageRows || len(b.kv) != 5 {
				t.Fatalf("initial KV rows %d, buffers %d", b.kvRows, len(b.kv))
			}
			run := func() []float32 {
				t.Helper()
				if _, err := b.forward(ctx, ids, 0); err != nil {
					t.Fatal(err)
				}
				if err := b.checkpoint(true); err != nil {
					t.Fatal(err)
				}
				guess, err := b.propose(ctx, ids, 65, tc.guesses)
				if err != nil {
					t.Fatal(err)
				}
				if b.kvRows < len(ids)+tc.guesses {
					t.Fatalf("draft needs %d rows, only %d allocated", len(ids)+tc.guesses, b.kvRows)
				}
				scores, err := b.verify(ctx, append([]int{65}, guess...), len(ids))
				if err != nil {
					t.Fatal(err)
				}
				if b.kvRows != limit {
					t.Fatalf("grew to %d rows, want %d", b.kvRows, limit)
				}
				result := slices.Clone(scores)
				if err := b.checkpoint(false); err != nil {
					t.Fatal(err)
				}
				next, err := b.forward(ctx, []int{66, 67}, len(ids))
				if err != nil {
					t.Fatal(err)
				}
				return append(result, next...)
			}
			if !slices.Equal(run(), run()) {
				t.Fatal("KV growth changed verification or retry logits")
			}
			if err := b.growKV(ctx, limit+1); err == nil {
				t.Fatal("grew beyond the configured context")
			}
		})
	}
}

func TestGPUMuseCacheGrowth(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != "metal" {
		t.Skip("run task test-gpu on Apple silicon")
	}
	dir := t.TempDir()
	if err := testmodel.Muse(dir); err != nil {
		t.Fatal(err)
	}
	c, err := readConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	snap, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	const limit = kvPageRows + 11
	ids := make([]int, limit)
	for i := range ids {
		ids[i] = 1 + i%127
	}
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprintf("kv%d", bits), func(t *testing.T) {
			p, err := c.Muse.Plan(c.Config, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			r, err := newGPU(p, Options{Backend: "metal", Bits: 4, KVBits: bits, Context: limit})
			if err != nil {
				t.Fatal(err)
			}
			defer r.close()
			b := r.(*nativeGPU)
			// Only the full-attention layer grows. The sliding layer
			// keeps its ring even after the first 4096 positions.
			if b.kvRows != kvPageRows || len(b.kv) != 2 {
				t.Fatalf("initial KV rows %d, buffers %d", b.kvRows, len(b.kv))
			}
			run := func() []float32 {
				t.Helper()
				if _, err := b.forward(context.Background(), ids[:kvPageRows], 0); err != nil {
					t.Fatal(err)
				}
				scores, err := b.forward(context.Background(), ids[kvPageRows:], kvPageRows)
				if err != nil {
					t.Fatal(err)
				}
				if b.kvRows != limit {
					t.Fatalf("grew to %d rows, want %d", b.kvRows, limit)
				}
				return slices.Clone(scores)
			}
			if !slices.Equal(run(), run()) {
				t.Fatal("Muse logits changed after growing linear KV past the sliding ring")
			}
		})
	}
}
