//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

// End a batch on the last dense row, then cross the same boundary
// inside a batch. Qwen also has a partial pool to carry across calls.
func TestGPUIndexerPrefix(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	check := func(t *testing.T, p *graph.Program, firstSparse int) {
		t.Helper()
		r, err := New(p, Options{Backend: Backend, WeightOptions: graph.WeightOptions{Bits: 4, Mapped: true}, Context: 512})
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		b := r.(*Executor)
		ids := make([]int, 48)
		for i := range ids {
			ids[i] = i + 1
		}
		run := func() []float32 {
			t.Helper()
			var all []float32
			for _, end := range []int{firstSparse, firstSparse - 1} {
				start := 0
				for _, pos := range []int{end, firstSparse + 2, 15, 32, len(ids)} {
					scores, err := b.Forward(context.Background(), ids[start:pos], start)
					if err != nil {
						t.Fatal(err)
					}
					all = append(all, scores...)
					start = pos
				}
			}
			return all
		}
		got := run()
		skipped := 0
		for i := range b.commands {
			if b.commands[i].minPosition != 0 {
				if int(b.commands[i].minPosition) != firstSparse {
					t.Fatalf("wrong first sparse row at step %d", i)
				}
				skipped++
				b.commands[i].minPosition = 0
			}
		}
		if skipped == 0 || !slices.Equal(got, run()) {
			t.Fatalf("dense prefix skipped %d steps, expected unchanged logits", skipped)
		}
	}
	t.Run("Mistral", func(t *testing.T) { check(t, testgraph.Mistral(t, false), 12) })
	t.Run("Qwen", func(t *testing.T) {
		cfg, q, snap := qwenFixture(t, testmodel.Random)
		p, err := q.Plan(cfg, snap, 512)
		if err != nil {
			t.Fatal(err)
		}
		check(t, p, 7)
	})
}

// The early batches end just far enough from the prompt tip for every
// assistant slot to be overwritten. The target still needs its own KV.
func TestGPUPrefillPrefix(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	cfg, m, snap := museFixture(t)
	assistant := t.TempDir()
	if err := testmodel.Assistant(assistant, false); err != nil {
		t.Fatal(err)
	}
	cfg.PromptBatch = 64
	const limit = 1024
	p, err := m.PlanDFlash2(cfg, snap, limit, assistant)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.PackKV(8); err != nil {
		t.Fatal(err)
	}
	const proposals = 3
	r, err := New(p, Options{Backend: Backend, WeightOptions: graph.WeightOptions{Bits: 4, Mapped: true}, KVBits: 8, Context: limit, DraftTokens: proposals})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	b := r.(*Executor)
	if want := (proposals + 1) * cfg.Vocab; len(b.many) != want {
		t.Fatalf("DFlash verification allocated %d logits, want %d", len(b.many), want)
	}
	if b.historyOps <= 0 || b.historyOps >= p.Output || b.minTail != p.Slots {
		t.Fatalf("unexpected early cutoff %d/%d, tail %d, ring %d", b.historyOps, p.Output, b.minTail, p.Slots)
	}
	ids := make([]int, 3*b.chunk+p.Slots)
	for i := range ids {
		ids[i] = 1 + i%127
	}
	ctx := context.Background()
	run := func() ([]float32, []int) {
		t.Helper()
		logits, err := b.Forward(ctx, ids, 0)
		if err != nil {
			t.Fatal(err)
		}
		saved := slices.Clone(logits)
		guess, err := b.Propose(ctx, ids, 65, proposals)
		if err != nil {
			t.Fatal(err)
		}
		return saved, slices.Clone(guess)
	}
	got, draft := run()
	b.historyOps = 0
	want, full := run()
	if !slices.Equal(got, want) || !slices.Equal(draft, full) {
		t.Fatalf("skipping prompt work changed target logits or assistant tokens (%v vs %v)", draft, full)
	}
}
