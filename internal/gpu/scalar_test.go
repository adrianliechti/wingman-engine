//go:build cgo && kerneltest

package gpu

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

type tracedTable struct {
	graph.TableSession
	calls  [][2]int
	second func() error
}

func (r *tracedTable) Fetch(dst []float32, ids []int, pos int) error {
	r.calls = append(r.calls, [2]int{pos, len(ids)})
	if len(r.calls) == 2 && r.second != nil {
		if err := r.second(); err != nil {
			return err
		}
	}
	return r.TableSession.Fetch(dst, ids, pos)
}

func TestNgramReadAhead(t *testing.T) {
	t.Setenv("WINGMAN_METAL_BATCH", "3")
	cfg, q, snap := qwenFixture(t, testmodel.Random)
	program, err := q.Plan(cfg, snap, 64)
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(program, Options{Backend: Backend, Context: 64})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	gpu := r.(*Executor)
	reads := &tracedTable{TableSession: gpu.table}
	gpu.table = reads

	ids := []int{10, 11, 15, 16, 17, 23, 28, 57, 76}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	reads.second = func() error { cancel(); return nil }
	if _, err = r.Forward(ctx, ids, 0); !errors.Is(err, context.Canceled) || len(reads.calls) != 2 {
		t.Fatalf("cancellation during read-ahead: %v, %v", reads.calls, err)
	}
	reads.calls = nil
	failure := errors.New("failed lexical read")
	reads.second = func() error { return failure }
	if _, err = r.Forward(context.Background(), ids, 0); !errors.Is(err, failure) || len(reads.calls) != 2 {
		t.Fatalf("failed read-ahead: %v, %v", reads.calls, err)
	}
	reads.calls, reads.second = nil, nil
	if _, err = r.Forward(context.Background(), ids[:2], 0); err != nil {
		t.Fatal(err)
	}
	logits, err := r.Forward(context.Background(), ids[2:], 2)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(reads.calls, [][2]int{{0, 2}, {2, 3}, {5, 3}, {8, 1}}) {
		t.Fatalf("unexpected lexical reads after retry: %v", reads.calls)
	}
	// Force the score buffer to fit fewer tokens as the history grows.
	// The asynchronous read needs to use the next chunk's size.
	want := slices.Clone(logits)
	reads.calls = nil
	gpu.scoreSpace = 15 * gpu.scoreHeads
	got, err := r.Forward(context.Background(), ids, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(reads.calls, [][2]int{{0, 3}, {3, 2}, {5, 1}, {6, 1}, {7, 1}, {8, 1}}) {
		t.Fatalf("unexpected variable chunk reads: %v", reads.calls)
	}
	if !slices.Equal(got, want) {
		t.Fatal("variable chunk boundaries changed scalar logits")
	}
}

func TestAttentionBatch(t *testing.T) {
	const limit = 32768
	const workspace = 1 << 20
	full := []graph.Step{{Kind: "score", Groups: 16, Dst: &graph.Buffer{N: limit * 16}}}
	for _, tc := range []struct {
		name  string
		steps []graph.Step
		want  int
	}{
		{"bounded", testgraph.Mistral(t, false).Steps, 32},
		{"full", full, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gpu := &Executor{chunk: 32}
			buffers := gpu.planAttention(tc.steps, workspace)
			if len(buffers) != 1 || gpu.batchSize(0, 32, true) != 32 || gpu.batchSize(limit-32, 32, true) != tc.want {
				t.Fatalf("score width %d batches %d, %d", gpu.scoreWidth, gpu.batchSize(0, 32, true), gpu.batchSize(limit-32, 32, true))
			}
		})
	}
	t.Run("fused", func(t *testing.T) {
		gpu := &Executor{chunk: 128, fusedLimit: limit}
		gpu.planAttention(full, workspace)
		for _, tc := range []struct {
			pos, n int
			prompt bool
			want   int
		}{
			{limit - 128, 128, true, 128}, {limit - 32, 32, true, 32},
			{limit - 31, 31, true, 2}, {limit - 128, 128, false, 2}, {limit - 127, 128, true, 2},
		} {
			if n := gpu.batchSize(tc.pos, tc.n, tc.prompt); n != tc.want {
				t.Fatalf("at %d for %d tokens (prompt %t), got %d, want %d", tc.pos, tc.n, tc.prompt, n, tc.want)
			}
		}
	})
	t.Run("compact", func(t *testing.T) {
		gpu := &Executor{chunk: 32}
		gpu.planAttention(full, 32*16*2051)
		gpu.compactPitch = 16 * 2051
		for _, tc := range []struct {
			pos, n int
			prompt bool
			want   int
		}{
			{4095, 32, true, 15}, {4096, 32, true, 32}, {limit - 32, 32, true, 32},
			{limit - 32, 16, true, 16}, {limit - 32, 15, true, 2}, {limit - 32, 32, false, 2},
		} {
			if n := gpu.batchSize(tc.pos, tc.n, tc.prompt); n != tc.want {
				t.Fatalf("at %d for %d tokens (prompt %t), got %d, want %d", tc.pos, tc.n, tc.prompt, n, tc.want)
			}
		}
	})
	t.Run("score storage", func(t *testing.T) {
		const capacity = 528 << 20
		const chunk = 2048
		steps := []graph.Step{{Kind: "score", Groups: 16, Dst: &graph.Buffer{N: limit * 16}, W: &graph.Buffer{N: limit/4 + 1}}}
		gpu := &Executor{chunk: chunk}
		gpu.planAttention(steps, capacity)
		if gpu.scoreSpace != (4096+chunk)*16*chunk || gpu.batchSize(4095, chunk, true) != chunk {
			t.Fatalf("unexpected storage for dense boundary: %d", gpu.scoreSpace)
		}
		// With compact dispatch disabled, the ordinary path must
		// still fit every batch, including the last partial chunk.
		for pos := 0; pos < limit; {
			n := gpu.batchSize(pos, limit-pos, true)
			if n <= 0 || (pos+n)*16*n > gpu.scoreSpace {
				t.Fatalf("unsafe dense batch at %d, size %d", pos, n)
			}
			pos += n
		}
		for _, kv := range []int{4, 8} {
			steps[0].KVBits = kv
			dense := &Executor{chunk: chunk}
			dense.planAttention(steps, capacity)
			if dense.scoreSpace != capacity {
				t.Fatalf("limited space for %d-bit KV", kv)
			}
		}
	})

}
