//go:build darwin && cgo && !kerneltest

package gpu

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

// Cross the allocation boundary either while writing a provisional draft
// row or during verification. Replay with the already grown buffers.
func TestGPUCacheGrowth(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != "metal" {
		t.Skip("run task test-gpu on Apple silicon")
	}
	cfg, q, snap := qwenFixture(t, testmodel.MTP)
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
			p, err := q.PlanMTP(cfg, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			r, err := New(p, Options{Backend: "metal", WeightOptions: graph.WeightOptions{Bits: 4, Mapped: true}, KVBits: bits, Context: limit, MTP: true})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			b := r.(*Executor)
			// Two K/V pairs plus the target's pre-mixer history.
			if b.kvRows != kvPageRows || len(b.kv) != 5 {
				t.Fatalf("initial KV rows %d, buffers %d", b.kvRows, len(b.kv))
			}
			run := func() []float32 {
				t.Helper()
				if _, err := b.Forward(ctx, ids, 0); err != nil {
					t.Fatal(err)
				}
				if err := b.Checkpoint(true); err != nil {
					t.Fatal(err)
				}
				guess, err := b.Propose(ctx, ids, 65, tc.guesses)
				if err != nil {
					t.Fatal(err)
				}
				if b.kvRows < len(ids)+tc.guesses {
					t.Fatalf("draft needs %d rows, only %d allocated", len(ids)+tc.guesses, b.kvRows)
				}
				scores, err := b.Verify(ctx, append([]int{65}, guess...), len(ids))
				if err != nil {
					t.Fatal(err)
				}
				if b.kvRows != limit {
					t.Fatalf("grew to %d rows, want %d", b.kvRows, limit)
				}
				result := slices.Clone(scores)
				if err := b.Checkpoint(false); err != nil {
					t.Fatal(err)
				}
				next, err := b.Forward(ctx, []int{66, 67}, len(ids))
				if err != nil {
					t.Fatal(err)
				}
				return append(result, next...)
			}
			initialBytes := r.Session().Bytes()
			want := run()
			grown := r.Session()
			small, err := r.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			defer small.Close()
			r.BindSession(small)
			defer r.BindSession(grown)
			if small.Bytes() != initialBytes || grown.Bytes() <= initialBytes || b.kvRows != kvPageRows {
				t.Fatal("new session inherited the grown KV allocation")
			}
			if _, err := r.Forward(context.Background(), []int{65, 66}, 0); err != nil {
				t.Fatal(err)
			}
			r.BindSession(grown)
			if b.kvRows != limit || !slices.Equal(want, run()) {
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
	cfg, m, snap := museFixture(t)
	const limit = kvPageRows + 11
	ids := make([]int, limit)
	for i := range ids {
		ids[i] = 1 + i%127
	}
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprintf("kv%d", bits), func(t *testing.T) {
			p, err := m.Plan(cfg, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			r, err := New(p, Options{Backend: "metal", WeightOptions: graph.WeightOptions{Bits: 4, Mapped: true}, KVBits: bits, Context: limit})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			b := r.(*Executor)
			// Only the full-attention layer grows. The sliding layer
			// keeps its ring even after the first 4096 positions.
			if b.kvRows != kvPageRows || len(b.kv) != 2 {
				t.Fatalf("initial KV rows %d, buffers %d", b.kvRows, len(b.kv))
			}
			run := func() []float32 {
				t.Helper()
				if _, err := b.Forward(context.Background(), ids[:kvPageRows], 0); err != nil {
					t.Fatal(err)
				}
				scores, err := b.Forward(context.Background(), ids[kvPageRows:], kvPageRows)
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
