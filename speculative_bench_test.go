package engine

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func benchmarkNumber(t *testing.T, key string, lo, hi int) int {
	t.Helper()
	n, err := strconv.Atoi(os.Getenv(key))
	if err != nil || n < lo || n > hi {
		t.Fatalf("%s must be in %d..%d", key, lo, hi)
	}
	return n
}

func benchmarkFlag(t *testing.T, key string) bool {
	t.Helper()
	switch os.Getenv(key) {
	case "1":
		return true
	case "", "0":
		return false
	default:
		t.Fatalf("%s must be 0 or 1", key)
		return false
	}
}

// Model tests and benchmarks can use the same predictor as the CLI.
func generationOptions(t *testing.T, opt Options) Options {
	t.Helper()
	opt.MTP = benchmarkFlag(t, "WM_MTP")
	opt.DFlash2 = os.Getenv("WM_ASSISTANT")
	opt.DraftTree = benchmarkFlag(t, "WM_DRAFT_TREE")
	if s := os.Getenv("WM_DRAFT_TOKENS"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil {
			t.Fatal(err)
		}
		opt.DraftTokens = n
	}
	return opt
}

// Match timeInterval's fixed number of decode steps. Ignore EOS in the
// inputs to those steps and report the unmasked prediction after the last.
func timeDraftDecode(t *testing.T, e *Engine, prompt []int, logits []float32, steps int, generated []int) (float64, int, []float32) {
	t.Helper()
	ctx := context.Background()
	e.prefix = append(e.prefix[:0], prompt...)
	left := steps
	var stats Speculation
	var final []float32
	draw := func(row []float32) int {
		left--
		if left > 0 {
			row[e.cfg.EOS] = float32(math.Inf(-1))
		} else {
			final = row
		}
		id := e.draw(row, 0, nil)
		if generated != nil && left > 0 {
			// Only the verified path reaches draw, including corrections.
			generated[steps-left] = id
		}
		return id
	}
	start := time.Now()
	logits[e.cfg.EOS] = float32(math.Inf(-1))
	id := sample(logits, 0, nil)
	if id < 0 {
		t.Fatal("invalid first token")
	}
	if generated != nil {
		generated[0] = id
	}
	for left > 1 {
		group, err := e.speculate(ctx, id, left, draw, &stats)
		if err != nil {
			t.Fatal(err)
		}
		id = group[len(group)-1]
	}
	if left == 1 {
		row, err := e.run.Forward(ctx, []int{id}, len(e.prefix))
		if err != nil {
			t.Fatal(err)
		}
		id = draw(row)
	}
	elapsed := time.Since(start)
	if id < 0 || left != 0 || stats.Verifications == 0 {
		t.Fatalf("invalid decode probe, %d remaining, last token %d, stats %+v", left, id, stats)
	}
	return float64(steps) / elapsed.Seconds(), id, final
}

// TestSpeculativeThroughput times user-visible greedy chat, including
// rendering, prefill, proposals, target checks, rollback and streaming.
// Measure each mode in its own open so two targets never share GPU RAM.
func TestSpeculativeThroughput(t *testing.T) {
	backend := os.Getenv("WINGMAN_SPEC")
	if backend == "" {
		t.Skip("run task bench-spec with a local checkpoint")
	}
	dir, err := ModelPath(os.Getenv("WM_MODEL"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := readConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	opts := modelOptions(t, backend)
	draft := opts
	draft.DraftTokens = benchmarkNumber(t, "WM_DRAFT_TOKENS", 0, 15)
	draft.DraftTree = benchmarkFlag(t, "WM_DRAFT_TREE")
	mode := "MTP"
	switch {
	case c.Ink != nil:
		mode, draft.MTP = "DSpark", true
	case c.Q4 != nil || c.M5 != nil:
		draft.MTP = true
	case c.Muse != nil:
		mode = "DFlash-2"
		if draft.DraftTree {
			mode += "-tree"
		}
		draft.DFlash2 = os.Getenv("WM_ASSISTANT")
		if draft.DFlash2 == "" {
			t.Fatal("Muse speculation requires WM_ASSISTANT")
		}
	default:
		t.Fatal("speculation requires Qwen4, Mistral 5, Inkling or Muse")
	}
	limit := benchmarkNumber(t, "WM_GENERATE", 2, 4096)
	runs := benchmarkNumber(t, "WM_RUNS", 1, 100)
	prompts := []struct{ label, text string }{
		{"B-tree", "In three paragraphs, explain why a B-tree reduces the number of disk reads. Include a numerical example."},
		{"Go", "Implement a bounded LRU cache in Go with Get and Put, using the standard library. Include a unit test. Start with the code."},
	}
	if p := os.Getenv("WM_SPEC_PROMPT"); p != "" {
		prompts = prompts[:1]
		prompts[0].label, prompts[0].text = "custom", p
	}
	type result struct {
		content string
		ids     []int
		end     Chunk
		elapsed time.Duration
	}
	measure := func(opt Options) []result {
		e, err := Open(dir, opt)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		run := func(prompt string, n int) result {
			e.resetPrefix()
			r := Request{Messages: []Message{{Role: "user", Text: prompt}}, MaxTokens: n}
			var text strings.Builder
			var end Chunk
			ids := make([]int, 0, n)
			start := time.Now()
			for chunk, err := range e.generate(context.Background(), r, func(id int) { ids = append(ids, id) }) {
				if err != nil {
					t.Fatal(err)
				}
				text.WriteString(chunk.Text)
				if chunk.Finish != "" {
					end = chunk
				}
			}
			if len(ids) != end.OutputTokens || end.OutputTokens == 0 || end.CachedTokens != 0 {
				t.Fatalf("unexpected usage %+v", end)
			}
			return result{text.String(), ids, end, time.Since(start)}
		}
		for _, p := range prompts {
			run(p.text, min(limit, 12))
		}
		out := make([]result, len(prompts))
		for i, p := range prompts {
			var samples []result
			for range runs {
				r := run(p.text, limit)
				if len(samples) > 0 && (samples[0].content != r.content || !slices.Equal(samples[0].ids, r.ids) || samples[0].end.Finish != r.end.Finish) {
					t.Fatalf("greedy response changed between trials for %s", p.label)
				}
				samples = append(samples, r)
			}
			slices.SortFunc(samples, func(a, b result) int { return cmp.Compare(a.elapsed, b.elapsed) })
			out[i] = samples[runs/2]
			if runs%2 == 0 {
				out[i].elapsed = (out[i].elapsed + samples[runs/2-1].elapsed) / 2
			}
		}
		return out
	}
	width, err := draftLength(c, draft)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("model=%s backend=%s bits=%d expert_bits=%d kv_bits=%d mode=%s guesses=%d tokens=%d runs=%d\n", dir, backend, opts.Bits, opts.ExpertBits, opts.KVBits, mode, width, limit, runs)
	ordinary := measure(opts)
	accelerated := measure(draft)
	fmt.Println("prompt   output  normal tok/s    draft tok/s   speedup   accepted   checks   same tokens   input")
	for i, p := range prompts {
		a, b := ordinary[i], accelerated[i]
		normal, fast := float64(a.end.OutputTokens)/a.elapsed.Seconds(), float64(b.end.OutputTokens)/b.elapsed.Seconds()
		stats := b.end.Speculation
		same := a.content == b.content && slices.Equal(a.ids, b.ids) && a.end.Finish == b.end.Finish && a.end.InputTokens == b.end.InputTokens
		fmt.Printf("%-8s %3d/%-3d    %9.2f      %9.2f     %4.2fx   %4d/%-4d %6d   %-10t %8d\n", p.label, a.end.OutputTokens, b.end.OutputTokens, normal, fast, fast/normal, stats.Accepted, stats.Proposed, stats.Verifications, same, a.end.InputTokens)
		if !same {
			first := 0
			for first < min(len(a.ids), len(b.ids)) && a.ids[first] == b.ids[first] {
				first++
			}
			t.Errorf("%s %s diverged after %d identical output tokens", mode, p.label, first)
		}
	}
}

// TestSampledThroughput follows glimmer-turbo's fixed-prompt benchmark.
// Time the first sampled token (including hidden reasoning) separately
// and pool the remaining tokens over their actual generation time.
func TestSampledThroughput(t *testing.T) {
	backend := os.Getenv("WINGMAN_SAMPLED")
	if backend == "" {
		t.Skip("run task bench-sampled with a local checkpoint")
	}
	type prompt struct {
		Name string `json:"name"`
		Text string `json:"text"`
	}
	var prompts []prompt
	if file := os.Getenv("WM_PROMPTS"); file != "" {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		if err = json.Unmarshal(data, &prompts); err != nil {
			t.Fatal(err)
		}
	} else {
		prompts = []prompt{{"prompt", os.Getenv("WM_PROMPT")}}
	}
	if len(prompts) == 0 {
		t.Fatal("empty prompt list")
	}
	for i, p := range prompts {
		if p.Name == "" || p.Text == "" {
			t.Fatalf("prompt %d needs a name and text", i+1)
		}
	}
	limit := benchmarkNumber(t, "WM_GENERATE", 2, 4096)
	runs := benchmarkNumber(t, "WM_RUNS", 1, 100)
	retry := benchmarkFlag(t, "WM_RETRY")
	opts := generationOptions(t, modelOptions(t, backend))
	opts.GPUSampling = benchmarkFlag(t, "WM_GPU_SAMPLING")
	opts.CUDAGraphs = benchmarkFlag(t, "WM_CUDA_GRAPHS")
	e, err := Open(os.Getenv("WM_MODEL"), opts)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	defaults := e.samplingDefaults(Request{})
	fmt.Printf("backend=%s model=%s kv=%d drafts=%d tree=%t gpu_sampling=%t cuda_graphs=%t temperature=%g top_k=%d top_p=%g min_p=%g presence=%g\n", backend, os.Getenv("WM_MODEL"), opts.KVBits, e.draftTokens, e.draftTree, opts.GPUSampling, opts.CUDAGraphs, defaults.Temperature, defaults.TopK, defaults.TopP, defaults.MinP, defaults.PresencePenalty)
	var duration time.Duration
	var tokens, steps int
	run := func(text string, seed, n int) (Chunk, time.Duration, time.Duration, []byte) {
		r := Request{Messages: []Message{{Role: "user", Text: text}}, MaxTokens: n, ModelSampling: true, Seed: uint64(seed)}
		var end Chunk
		var first time.Time
		buf := make([]byte, 0, 4*n)
		start := time.Now()
		for c, err := range e.generate(context.Background(), r, func(id int) {
			if first.IsZero() {
				first = time.Now()
			}
			buf = binary.LittleEndian.AppendUint32(buf, uint32(id))
		}) {
			if err != nil {
				t.Fatal(err)
			}
			if c.Finish != "" {
				end = c
			}
		}
		elapsed := time.Since(first)
		if first.IsZero() || len(buf)/4 != end.OutputTokens || end.Finish == ContextLimit {
			t.Fatalf("check context length and usage %+v", end)
		}
		return end, first.Sub(start), elapsed, buf
	}
	run("Say hello.", 0, min(30, limit))
	fmt.Println("prompt seed input first_token_s output decode_tok/s tokens/step token_crc32")
	for _, p := range prompts {
		startTokens, startTime := tokens, duration
		for seed := 1; seed <= runs; seed++ {
			e.resetPrefix()
			end, first, decode, ids := run(p.Text, seed, limit)
			if end.CachedTokens != 0 {
				t.Fatal("unexpected warm prompt")
			}
			n := end.OutputTokens - 1
			// An accepted end token needs no extra correction. A final
			// single-token step can run without the predictor.
			calls := max(n-end.Speculation.Accepted, end.Speculation.Verifications)
			fmt.Printf("%q %d %d %.4f %d %.2f %.2f %08x\n", p.Name, seed, end.InputTokens, first.Seconds(), end.OutputTokens, float64(n)/decode.Seconds(), float64(n)/float64(max(calls, 1)), crc32.ChecksumIEEE(ids))
			if opts.CUDAGraphs {
				fmt.Printf("cuda_graph_replays=%d\n", end.CUDAGraphReplays)
			}
			if n > 0 {
				tokens += n
				steps += calls
				duration += decode
			}
			if retry {
				again, wait, _, replay := run(p.Text, seed, limit)
				if again.Finish != end.Finish || !bytes.Equal(ids, replay) {
					t.Fatalf("%q seed %d changed on retry", p.Name, seed)
				}
				fmt.Printf("retry %q seed=%d cached=%d/%d first_token_ms=%.3f same_tokens=true\n",
					p.Name, seed, again.CachedTokens, again.InputTokens, float64(wait)/float64(time.Millisecond))
			}
		}
		if len(prompts) > 1 && runs > 1 && tokens > startTokens {
			seconds := (duration - startTime).Seconds()
			fmt.Printf("summary %q %d decode tokens in %.3fs, %.2f tok/s\n", p.Name, tokens-startTokens, seconds, float64(tokens-startTokens)/seconds)
		}
	}
	if tokens == 0 {
		t.Fatal("all requests ended at their first token")
	}
	fmt.Printf("pooled %d continuations, %d decode tokens in %.3fs, %.2f tok/s, %.2f tokens/step, %.2f ms/step\n", len(prompts)*runs, tokens, duration.Seconds(), float64(tokens)/duration.Seconds(), float64(tokens)/float64(steps), duration.Seconds()*1000/float64(steps))
}
