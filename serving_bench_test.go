package engine

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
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
func servingWave(t *testing.T, e *Engine, clients, run, limit int, passage string) ([]servingResult, time.Duration) {
	t.Helper()
	cities := []string{"Paris", "Zürich", "Berlin", "Madrid", "Rome", "Oslo", "Tokyo", "Singapore"}
	results := make([]servingResult, clients)
	var ready, done sync.WaitGroup
	ready.Add(clients)
	done.Add(clients)
	gate := make(chan struct{})
	var start time.Time
	var expected int
	for i := range results {
		r := Request{
			Cache:     CacheControl{Key: fmt.Sprintf("run-%d-client-%d", run, i)},
			MaxTokens: limit,
		}
		if passage == "" {
			r.Prompt = fmt.Sprintf("Notebook %d. List 100 different cities with the name of their country.\n1. %s", i, cities[i%len(cities)])
		} else {
			// Seed a different key before timing either side of the comparison.
			prefix := fmt.Sprintf("Experiment number %d. Summarize this text.\n%s\n", run-1, passage)
			r.Cache.Explicit, r.Cache.ThroughMessage, r.Cache.ThroughByte = true, 1, len(prefix)
			r.Messages = []Message{{Role: "user", Text: prefix + "How many stations are there?"}}
			_, seed, err := collect(e, r)
			mark := seed.CachedTokens + seed.CacheWriteTokens
			if err != nil || mark <= 0 || mark >= seed.InputTokens || seed.Finish == ContextLimit {
				t.Fatalf("invalid prefix seed %+v, err=%v", seed, err)
			}
			if e.sharedPrefix {
				if seed.SessionBytes > e.sessions.budget {
					t.Fatalf("seed needs %d bytes, increase SESSION_CACHE_MIB", seed.SessionBytes)
				}
				expected = mark
			}
			r.Cache.Key += "-probe"
			r.Messages[0].Text = prefix + "Which day do they meet?"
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
		if c.CachedTokens != expected || c.SharedTokens != expected || expected > 0 && c.CacheWriteTokens != 0 {
			t.Fatalf("run %d client %d expected %d shared tokens, got %+v", run, i, expected, c)
		}
		if c.Finish == "" || c.Finish == ContextLimit || c.OutputTokens != len(v.ids) ||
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
// against its serial reference. A different completion is a failed comparison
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
	if os.Getenv("WM_SESSION_CACHE_MIB") != "" {
		opts.SessionCacheBytes = int64(benchmarkNumber(t, "WM_SESSION_CACHE_MIB", 0, 1<<30)) << 20
	}
	var passage string
	if benchmarkFlag(t, "WM_SHARED_PREFIX") {
		if opts.SessionCacheBytes == 0 || clients != 1 || parallel != 1 {
			t.Fatal("SHARED_PREFIX requires SESSION_CACHE_MIB > 0, CLIENTS=1 and PARALLEL=1")
		}
		data, err := os.ReadFile("testdata/bench.txt")
		if err != nil {
			t.Fatal(err)
		}
		passage = strings.Repeat(string(data)+"\n", 4)
	}
	fmt.Printf("model=%s backend=%s bits=%d kv=%d paged=%t clients=%d generate=%d runs=%d\n", model, backend, opts.Bits, opts.KVBits, opts.PagedKV, clients, limit, runs)

	reference := make([][]servingResult, runs)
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
		if o.SessionCacheBytes > 0 {
			s := e.ExpertCacheStats()
			fmt.Printf("shared_prefix=%t session_cache_mib=%d routed_expert_device_bytes=%d routed_expert_weight_bytes=%d\n",
				o.SharedPrefix, o.SessionCacheBytes>>20, s.DeviceBytes, s.WeightBytes)
		}
		fmt.Println("run output batched/steps all_first_ms wall_s output_tok/s")
		rates, firsts := make([]float64, runs), make([]float64, runs)
		total, grouped := 0, 0
		for run := range runs {
			rows, elapsed := servingWave(t, e, clients, run+1, limit, passage)
			index := 0
			if passage != "" {
				index = run // Each round has a different experiment number.
			}
			if reference[index] == nil {
				reference[index] = rows
			}
			output, batched := 0, 0
			for i, v := range rows {
				if o.SessionCacheBytes > 0 {
					c := v.end
					fmt.Printf("run=%d client=%d session_bytes=%d shared_tokens=%d/%d shared_kv_bytes=%d\n",
						run+1, i, c.SessionBytes, c.SharedTokens, c.InputTokens, c.SharedKVBytes)
				}
				ref := reference[index][i]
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
	if passage != "" {
		opts.SharedPrefix = true
		measure(opts)
	} else if parallel > 1 {
		opts.Parallel, opts.PrefillQuantum = parallel, quantum
		measure(opts)
	}
}
