package engine

import (
	"context"
	"fmt"
	"os"
	"slices"
	"sync"
	"testing"
	"time"
)

type servingResult struct {
	end   Chunk
	ids   []int
	first time.Duration
	err   error
}

// All clients arrive together. The common clock includes queueing, prefill,
// sampling and decoding but excludes model loading and goroutine creation.
func servingWave(t *testing.T, e *Engine, clients, run, limit int) ([]servingResult, time.Duration) {
	t.Helper()
	cities := []string{"Paris", "Zürich", "Berlin", "Madrid", "Rome", "Oslo", "Tokyo", "Singapore"}
	results := make([]servingResult, clients)
	var ready, done sync.WaitGroup
	ready.Add(clients)
	done.Add(clients)
	gate := make(chan struct{})
	var start time.Time
	for i := range results {
		r := Request{
			Cache:     CacheControl{Key: fmt.Sprintf("run-%d-client-%d", run, i)},
			Prompt:    fmt.Sprintf("Notebook %d. List 100 different cities with the name of their country.\n1. %s", i, cities[i%len(cities)]),
			MaxTokens: limit,
		}
		go func() {
			defer done.Done()
			out := &results[i]
			out.ids = make([]int, 0, limit)
			ready.Done()
			<-gate
			for c, err := range e.generate(context.Background(), r, func(id int) {
				if len(out.ids) == 0 {
					out.first = time.Since(start)
				}
				out.ids = append(out.ids, id)
			}) {
				if err != nil {
					out.err = err
					return
				}
				if c.Finish != "" {
					out.end = c
				}
			}
		}()
	}
	ready.Wait()
	start = time.Now()
	close(gate)
	done.Wait()
	elapsed := time.Since(start)
	for i, v := range results {
		if v.err != nil {
			t.Fatalf("run %d client %d failed with %v", run, i, v.err)
		}
		c := v.end
		if c.Finish == "" || c.Finish == ContextLimit || c.CachedTokens != 0 || c.OutputTokens != len(v.ids) ||
			c.BatchedTokens < 0 || c.BatchedTokens >= c.OutputTokens {
			t.Fatalf("run %d client %d produced unexpected usage %+v", run, i, c)
		}
	}
	return results, elapsed
}

func servingMedian(values []float64) float64 {
	slices.Sort(values)
	return (values[(len(values)-1)/2] + values[len(values)/2]) / 2
}

// TestServingThroughput compares each client's raw token sequence and finish
// against its first serial run. A different completion is a failed comparison
// even when the two runs generate the same number of tokens.
func TestServingThroughput(t *testing.T) {
	backend := os.Getenv("WINGMAN_SERVING")
	if backend == "" {
		t.Skip("run task bench-serving with a local checkpoint")
	}
	model := os.Getenv("WM_MODEL")
	clients := benchmarkNumber(t, "WM_CLIENTS", 1, 256)
	parallel := benchmarkNumber(t, "WM_PARALLEL", 1, 256)
	quantum := benchmarkNumber(t, "WM_PREFILL_QUANTUM", 0, 1<<20)
	if parallel == 1 && quantum != 0 {
		t.Fatal("PREFILL_QUANTUM requires PARALLEL > 1")
	}
	limit := benchmarkNumber(t, "WM_GENERATE", 2, 4096)
	runs := benchmarkNumber(t, "WM_RUNS", 1, 100)
	opts := modelOptions(t, backend)
	opts.PagedKV = benchmarkFlag(t, "WM_PAGED_KV")
	fmt.Printf("model=%s backend=%s bits=%d kv=%d paged=%t clients=%d generate=%d runs=%d\n", model, backend, opts.Bits, opts.KVBits, opts.PagedKV, clients, limit, runs)

	var reference []servingResult
	measure := func(o Options) {
		t.Helper()
		e, err := Open(model, o)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		warm := Request{Prompt: "List all planets starting with the planet closest to Earth.\n1.", MaxTokens: 8}
		if _, _, err := collect(e, warm); err != nil {
			t.Fatal(err)
		}
		fmt.Printf("parallel=%d context=%d prefill_quantum=%d\n", o.Parallel, e.limit, o.PrefillQuantum)
		fmt.Println("run output batched/steps all_first_ms wall_s output_tok/s")
		rates, firsts := make([]float64, runs), make([]float64, runs)
		total, grouped := 0, 0
		for run := range runs {
			rows, elapsed := servingWave(t, e, clients, run+1, limit)
			if reference == nil {
				reference = rows
			}
			output, batched := 0, 0
			for i, v := range rows {
				ref := reference[i]
				if !slices.Equal(v.ids, ref.ids) || v.end.Finish != ref.end.Finish {
					n := commonTokens(v.ids, ref.ids)
					t.Errorf("parallel=%d run=%d client=%d matched %d tokens, next ID %v vs %v, length %d vs %d, finish %q vs %q",
						o.Parallel, run+1, i, n, v.ids[n:min(n+1, len(v.ids))], ref.ids[n:min(n+1, len(ref.ids))], len(v.ids), len(ref.ids), v.end.Finish, ref.end.Finish)
				}
				firsts[run] = max(firsts[run], float64(v.first)/float64(time.Millisecond))
				output += v.end.OutputTokens
				batched += v.end.BatchedTokens
			}
			rates[run] = float64(output) / elapsed.Seconds()
			total += output
			grouped += batched
			fmt.Printf("%d %d %d/%d %.2f %.3f %.2f\n", run+1, output, batched, output-clients, firsts[run], elapsed.Seconds(), rates[run])
		}
		fmt.Printf("parallel=%d median_output_tok/s=%.2f median_all_first_ms=%.2f output=%d batched=%d/%d\n",
			o.Parallel, servingMedian(rates), servingMedian(firsts), total, grouped, total-runs*clients)
	}
	opts.Parallel = 1
	measure(opts)
	if parallel > 1 {
		opts.Parallel, opts.PrefillQuantum = parallel, quantum
		measure(opts)
	}
}
