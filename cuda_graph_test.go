package engine

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
)

func TestCUDAGraphBackend(t *testing.T) {
	if _, err := Open(qFixture(t), Options{CUDAGraphs: true}); err == nil {
		t.Fatal("CPU accepted CUDA graph replay")
	}
}

func TestGPUCUDAGraph(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != "cuda" {
		t.Skip("requires CUDA")
	}
	for _, dir := range []string{qFixture(t), museFixture(t), gemmaFixture(t, true, false), inklingFixture(t)} {
		o := Options{Backend: "cuda", Context: 512, KVBits: 4}
		e, err := Open(dir, o)
		if err != nil {
			t.Fatal(err)
		}
		t.Run(e.cfg.Type, func(t *testing.T) {
			defer e.Close()
			o.CUDAGraphs = true
			captured, err := Open(dir, o)
			if err != nil {
				t.Fatal(err)
			}
			defer captured.Close()
			checkCUDAGraph(t, e.run, captured.run)
		})
	}
	t.Run("mistral", func(t *testing.T) {
		p := testgraph.Mistral(t, false)
		open := func(enabled bool) graph.Executor {
			r, err := newGPU(p, Options{Backend: "cuda", Context: 512, CUDAGraphs: enabled})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(r.Close)
			return r
		}
		checkCUDAGraph(t, open(false), open(true))
	})
	t.Run("sampling", func(t *testing.T) {
		e := fixture(t, Options{Backend: "cuda", Context: 128, CUDAGraphs: true, GPUSampling: true})
		r := Request{Messages: []Message{{Role: "user", Text: "hello there"}}}
		for i := range 3 {
			got, final, err := collect(e, r)
			want := final.OutputTokens - 1
			if i == 0 {
				want-- // first launch captures the graph
			}
			if err != nil || got != "OK" || final.CUDAGraphReplays != want || (i > 0 && want < 1) {
				t.Fatalf("request %d, text %q, usage %+v, want %d replays, err %v", i, got, final, want, err)
			}
		}
	})
}

// Compare every logit across short and long attention, pool boundaries,
// changing token IDs and a second session with a different set of KV pointers.
func checkCUDAGraph(t *testing.T, plain, captured graph.Executor) {
	t.Helper()
	replays := captured.(interface{ GraphReplays() int }).GraphReplays
	check := func(pos, n, salt int) {
		t.Helper()
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (salt + (pos+i)*37) % 253
		}
		want, err := plain.Forward(context.Background(), ids, pos)
		if err != nil {
			t.Fatal(err)
		}
		got, err := captured.Forward(context.Background(), ids, pos)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("replay changed logits at %d, n=%d salt=%d, err %v", pos, n, salt, err)
		}
	}
	for i := range 19 {
		check(i, 1, 7)
	}
	before := replays()
	if before < 15 {
		t.Fatalf("only %d of 19 single-token calls replayed", before)
	}
	withOtherSession(t, plain, func() {
		withOtherSession(t, captured, func() {
			check(0, 19, 11)
			check(19, 1, 11)
			if replays() != before {
				t.Fatal("a graph with different history addresses was reused")
			}
			check(20, 1, 11)
		})
	})
	check(19, 1, 7)
	if replays() != before+1 {
		t.Fatal("expected one replay in the other session and a new capture on return")
	}
	at := 20
	for _, start := range []int{62, 126, 254} {
		check(at, start-at, 7)
		for i := range 5 {
			check(start+i, 1, 7)
		}
		at = start + 5
	}
}
