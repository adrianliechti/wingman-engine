//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package engine

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestMappedWeights(t *testing.T) {
	dir := t.TempDir()
	opt := Options{Bits: 8, ExpertBits: 4, ExpertGroupSize: 64, CacheDir: dir}
	tensor := checkpoint.Tensor{File: filepath.Join(dir, "experts"), DType: "BF16", Shape: []int{32, 256, 1024}, Size: 16 << 20}
	if err := os.WriteFile(tensor.File, make([]byte, tensor.Size), 0600); err != nil {
		t.Fatal(err)
	}
	var buffers []*graph.Buffer
	for range 11 {
		buffers = append(buffers, &graph.Buffer{Name: "bank", Tensor: tensor, Expert: true})
	}
	buffers[2].Tensor.File += ".missing"
	r := prefetchWeights(buffers, opt)
	defer r.close()
	for _, v := range buffers[:2] {
		if len(r.pending) != min(8, runtime.GOMAXPROCS(0)) {
			t.Fatalf("got %d pending reads", len(r.pending))
		}
		w, _, err := r.load(v)
		if err != nil {
			t.Fatal(err)
		}
		if w.Bits != 4 || !w.Q4Group64 {
			t.Error("lost routed expert packing options")
		}
		w.Close()
	}
	if _, _, err := r.load(buffers[2]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected a missing weight error, got %v", err)
	}
}

// End a batch on the last dense row, then cross the same boundary
// inside a batch. Qwen also has a partial pool to carry across calls.
func TestGPUIndexerPrefix(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != nativeBackend {
		t.Skip("run task test-gpu")
	}
	check := func(t *testing.T, p *graph.Program, firstSparse int) {
		t.Helper()
		r, err := newGPU(p, Options{Backend: nativeBackend, Bits: 4, Context: 512})
		if err != nil {
			t.Fatal(err)
		}
		defer r.close()
		b := r.(*nativeGPU)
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
					scores, err := b.forward(context.Background(), ids[start:pos], start)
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
	t.Run("Mistral", func(t *testing.T) { check(t, mistralFixture(t), 12) })
	t.Run("Qwen", func(t *testing.T) {
		dir := qFixture(t)
		c, err := readConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		snap, err := checkpoint.Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		p, err := planModel(c, snap, 512)
		if err != nil {
			t.Fatal(err)
		}
		check(t, p, 7)
	})
}

// The early batches end just far enough from the prompt tip for every
// assistant slot to be overwritten. The target still needs its own KV.
func TestGPUPrefillPrefix(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != nativeBackend {
		t.Skip("run task test-gpu")
	}
	dir, assistant := museFixture(t), t.TempDir()
	if err := testmodel.Assistant(assistant, false); err != nil {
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
	c.PromptBatch = 64
	const limit = 1024
	p, err := c.Muse.PlanDFlash2(c.Config, snap, limit, assistant)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.PackKV(8); err != nil {
		t.Fatal(err)
	}
	r, err := newGPU(p, Options{Backend: nativeBackend, Bits: 4, KVBits: 8, Context: limit, DFlash2: assistant})
	if err != nil {
		t.Fatal(err)
	}
	defer r.close()
	b := r.(*nativeGPU)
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
		logits, err := b.forward(ctx, ids, 0)
		if err != nil {
			t.Fatal(err)
		}
		saved := slices.Clone(logits)
		guess, err := b.propose(ctx, ids, 65, 3)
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
