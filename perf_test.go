package engine

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// Use the same packing choices for model checks, chat and throughput.
func modelOptions(t *testing.T, backend string) Options {
	t.Helper()
	number := func(key string, fallback int) int {
		raw := os.Getenv(key)
		if raw == "" {
			return fallback
		}
		n, err := strconv.Atoi(raw)
		if err != nil {
			t.Fatalf("%s must be a number", key)
		}
		return n
	}
	group := number("WM_EXPERT_GROUP_SIZE", 0)
	expertMiB := int64(number("WM_EXPERT_CACHE_MIB", 0))
	if expertMiB < 0 || expertMiB > math.MaxInt64>>20 {
		t.Fatal("invalid EXPERT_CACHE_MIB")
	}
	if group != 0 {
		fmt.Printf("INT4 routed expert group size %d\n", group)
	}
	return Options{
		Backend:          backend,
		Context:          number("WM_CONTEXT", 0),
		Bits:             number("WM_BITS", 4),
		ExpertBits:       number("WM_EXPERT_BITS", 0),
		ExpertGroupSize:  group,
		ExpertCacheBytes: expertMiB << 20,
		KVBits:           number("WM_KV_BITS", 32),
	}
}

// TestThroughput mirrors ds4-bench --teacher-forced-decode. The continuation
// comes from the input file, so EOS and sampling cannot change the workload.
func TestThroughput(t *testing.T) {
	backend := os.Getenv("WINGMAN_BENCH")
	if backend == "" {
		t.Skip("run task bench with a local checkpoint")
	}
	number := func(name string, low int) int {
		t.Helper()
		n, err := strconv.Atoi(os.Getenv(name))
		if err != nil || n < low {
			t.Fatalf("%s must be an integer >= %d", name, low)
		}
		return n
	}
	decode := number("WM_DECODE", 2)
	var lengths []int
	if sweep := os.Getenv("WM_LENGTHS"); sweep != "" {
		for _, raw := range strings.Split(sweep, ",") {
			n, err := strconv.Atoi(raw)
			if err != nil || n < 1 || n > 1<<20 {
				t.Fatalf("invalid length %q", raw)
			}
			lengths = append(lengths, n)
		}
	} else {
		lengths = []int{number("WM_PREFILL", 1)}
	}
	prefill := slices.Max(lengths)
	opts := modelOptions(t, backend)
	path := os.Getenv("WM_INPUT")
	if path == "" {
		path = "testdata/bench.txt"
	}
	input, err := os.ReadFile(path)
	if opts.Context == 0 && prefill+decode > 4096 {
		opts.Context = prefill + decode
	}
	if opts.Context != 0 && os.Getenv("WM_CHAT") != "1" && prefill > opts.Context-decode {
		t.Fatalf("prompt and decode need %d tokens but CONTEXT is %d", prefill+decode, opts.Context)
	}
	if err != nil {
		t.Fatal(err)
	}
	dir, err := ModelPath(os.Getenv("WM_MODEL"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := readConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if c.Jina != "" {
		t.Fatalf("decode throughput requires a generative checkpoint, use task test-model for %s", c.Jina)
	}
	for _, mode := range []string{"KV", "WEIGHTS", "ACTIVATIONS"} {
		if os.Getenv("WM_COMPARE_"+mode) == "1" {
			benchmarkPrecision(t, dir, opts, string(input), prefill, decode, mode)
			return
		}
	}
	if opts.KVBits == 0 {
		opts.KVBits = 32
	}
	if os.Getenv("WM_CHAT") == "1" || os.Getenv("WM_GREEDY") == "1" {
		opts = generationOptions(t, opts)
	}
	fmt.Printf("model=%s backend=%s bits=%d expert_bits=%d kv_bits=%d\n", dir, opts.Backend, opts.Bits, opts.ExpertBits, opts.KVBits)
	started := time.Now()
	e, err := Open(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("open %v  context %d\n", time.Since(started).Round(time.Millisecond), e.limit)
	if s := e.ExpertCacheStats(); s.WeightBytes > 0 {
		fmt.Printf("routed experts %d/%d bytes on GPU\n", s.DeviceBytes, s.WeightBytes)
	}
	defer func() {
		start := time.Now()
		e.Close()
		fmt.Printf("close %v\n", time.Since(start).Round(time.Millisecond))
	}()
	if os.Getenv("WM_CHAT") == "1" {
		benchmarkChat(t, e, string(input))
		return
	}
	ids := e.tok.Encode(string(input))
	if maxTokens := min(len(ids), e.limit); prefill > maxTokens-decode {
		t.Fatalf("PREFILL + DECODE must fit the benchmark text and context (max %d)", maxTokens)
	}
	// Starting at position zero rebuilds all state, including the recurrent
	// layers. The second pass can reuse OS pages but no completed prefix.
	if profiler, ok := e.run.(interface{ BenchmarkStats(int) string }); ok {
		profiler.BenchmarkStats(0)
	}
	if e.draftTokens > 0 {
		fmt.Printf("up to %d draft tokens per check, tree=%t, including predictor history setup in decode time\n", e.draftTokens, e.draftTree)
	}
	if os.Getenv("WM_INTERVALS") == "1" {
		benchmarkIntervals(t, e, ids, lengths, decode)
		return
	}
	if os.Getenv("WM_LENGTHS") != "" {
		benchmarkSweep(t, e, ids, lengths, decode)
		return
	}
	if os.Getenv("WM_COMPARE") == "1" {
		compareMetal(t, e, ids, prefill, decode)
		return
	}
	for _, pass := range []string{"first", "repeat"} {
		fmt.Println(pass)
		timeForward(t, e, ids, prefill, decode, true)
	}
}

// Measure in both orders to reduce the effects of cache warming and heat.
// Token IDs shown are the greedy choices at the end of each phase.
func compareMetal(t *testing.T, e *Engine, ids []int, prefill, decode int) {
	t.Helper()
	gpu, ok := e.run.(interface{ BenchmarkMode(int, int) })
	if !ok {
		t.Fatal("comparison requires Metal")
	}
	modes := []struct {
		name  string
		chunk int
		level int
	}{
		{"baseline", 32, 0},
		{"multirow", 64, 1},
		{"residual", 64, 2},
		{"wide", 64, 3},
	}
	order := []int{0, 1, 2, 3, 3, 2, 1, 0}
	if e.cfg.Muse != nil {
		modes[2].name, modes[2].level = "single-row", 0
		order = []int{0, 2, 1, 1, 2, 0}
	}
	fmt.Println("warming up")
	gpu.BenchmarkMode(64, 3)
	timeForward(t, e, ids, prefill, decode, false)
	fmt.Println("kernel     chunk  prefill tok/s  decode tok/s   top IDs after prompt/decode")
	for _, i := range order {
		v := modes[i]
		gpu.BenchmarkMode(v.chunk, v.level)
		pp, tg, a, b := timeForward(t, e, ids, prefill, decode, false)
		fmt.Printf("%-10s %5d %14.2f %13.2f   %d/%d\n", v.name, v.chunk, pp, tg, a, b)
	}
}

func timeForward(t *testing.T, e *Engine, ids []int, prefill, decode int, verbose bool) (float64, float64, int, int) {
	return timeInterval(t, e, ids, 0, prefill, decode, verbose, false)
}

// Teacher forcing and KV comparisons measure the complete output
// distribution even when greedy generation would need only its maximum.
func (e *Engine) fullLogits(ctx context.Context, ids []int, pos int) ([]float32, error) {
	logits, err := e.run.Forward(ctx, ids, pos)
	if err == nil && e.Task() != "decide" {
		e.softcap(logits)
	}
	return logits, err
}

func printDecodeHashes(t *testing.T, pos, first, last int, prompt, final []float32, generated []int) {
	t.Helper()
	digest := sha256.New()
	for _, row := range [][]float32{prompt, final} {
		if err := binary.Write(digest, binary.LittleEndian, row); err != nil {
			t.Fatal(err)
		}
	}
	fmt.Printf("pos=%d first=%d last=%d logits=%x ids=%x\n", pos, first, last,
		digest.Sum(nil), sha256.Sum256([]byte(fmt.Sprint(generated))))
}

func timeInterval(t *testing.T, e *Engine, ids []int, pos, prefill, decode int, verbose, save bool) (float64, float64, int, int) {
	t.Helper()
	ctx := context.Background()
	forward := func(start, end int) []float32 {
		logits, err := e.fullLogits(ctx, ids[start:end], start)
		if err != nil {
			t.Fatal(err)
		}
		return logits
	}
	check := func(logits []float32) int {
		if len(logits) != e.cfg.Vocab {
			t.Fatal("invalid benchmark logits size")
		}
		best := sample(logits, 0, nil)
		if best < 0 {
			t.Fatal("invalid benchmark logits")
		}
		return best
	}
	previous := e.ExpertCacheStats()
	report := func(tokens int) {
		if verbose && previous.DeviceBytes < previous.WeightBytes {
			s := e.ExpertCacheStats()
			fmt.Printf("  routed experts %d bytes uploaded, %d hits, %d misses\n",
				s.UploadBytes-previous.UploadBytes, s.Hits-previous.Hits, s.Misses-previous.Misses)
			previous = s
		}
		if profiler, ok := e.run.(interface{ BenchmarkStats(int) string }); ok {
			stats := profiler.BenchmarkStats(tokens)
			if verbose {
				fmt.Print(stats)
			}
		}
	}
	greedy := os.Getenv("WM_GREEDY") == "1"
	start := time.Now()
	logits := forward(pos, prefill)
	elapsed := time.Since(start)
	first := check(logits)
	pp := float64(prefill-pos) / elapsed.Seconds()
	if verbose {
		fmt.Printf("prefill %d tokens in %v  %.2f tok/s\n", prefill, elapsed.Round(time.Microsecond), pp)
	}
	report(prefill - pos)
	if save {
		if err := e.run.Checkpoint(true); err != nil {
			t.Fatal(err)
		}
	}
	// A kernel comparison should catch divergent continuations even when
	// the first and last predicted tokens happen to agree. Copy the first
	// row before EOS masking, and hash both rows outside the timed sections.
	var promptLogits []float32
	var generated []int
	if greedy && os.Getenv("WM_BENCH_HASHES") == "1" {
		promptLogits = slices.Clone(logits)
		generated = make([]int, decode)
	}
	if greedy && e.draftTokens > 0 {
		tg, last, final := timeDraftDecode(t, e, ids[:prefill], logits, decode, generated)
		if generated != nil {
			// Verification returns raw logits. Match fullLogits after timing.
			e.softcap(final)
			printDecodeHashes(t, prefill, first, last, promptLogits, final, generated)
		}
		if save {
			if err := e.run.Checkpoint(false); err != nil {
				t.Fatal(err)
			}
		}
		report(decode)
		return pp, tg, first, last
	}
	step := func(i int) {
		if !greedy {
			logits = forward(i, i+1)
			return
		}
		logits[e.cfg.EOS] = float32(math.Inf(-1))
		id := check(logits)
		if generated != nil {
			generated[i-prefill] = id
		}
		var err error
		logits, err = e.fullLogits(ctx, []int{id}, i)
		if err != nil {
			t.Fatal(err)
		}
	}
	start = time.Now()
	step(prefill)
	steady := time.Now()
	for i := prefill + 1; i < prefill+decode; i++ {
		step(i)
	}
	end := time.Now()
	last := check(logits)
	if generated != nil {
		printDecodeHashes(t, prefill, first, last, promptLogits, logits, generated)
	}
	if save {
		if err := e.run.Checkpoint(false); err != nil {
			t.Fatal(err)
		}
	}
	tg := float64(decode) / end.Sub(start).Seconds()
	if verbose {
		fmt.Printf("decode  %d tokens in %v  %.2f tok/s  first step %.2f ms  steady %.2f tok/s\n",
			decode, end.Sub(start).Round(time.Microsecond), tg,
			steady.Sub(start).Seconds()*1000, float64(decode-1)/end.Sub(steady).Seconds())
	}
	report(decode)
	return pp, tg, first, last
}

// Advance only the new interval, restoring recurrent state after each
// generation probe. The prefix KV rows stay in place.
func benchmarkIntervals(t *testing.T, e *Engine, ids, lengths []int, decode int) {
	if e.slots > 0 && e.slots < e.limit && decode > e.slots-e.window {
		t.Fatal("probe would overwrite sliding keys")
	}
	fmt.Println("ctx_tokens,prefill_tokens,prefill_tps,gen_tokens,gen_tps")
	pos := 0
	for i, n := range lengths {
		if n <= pos {
			t.Fatal("context frontiers must increase")
		}
		pp, tg, _, _ := timeInterval(t, e, ids, pos, n, decode, false, i+1 < len(lengths))
		fmt.Printf("%d,%d,%.2f,%d,%.2f\n", n, n-pos, pp, decode, tg)
		pos = n
	}
}

// Use ds4's repeat counts. Start each prompt from an empty state.
// bench-prefill follows the input text, bench-ds4 uses greedy decoding.
func benchmarkSweep(t *testing.T, e *Engine, ids, lengths []int, decode int) {
	t.Helper()
	median := func(v []float64) float64 {
		slices.Sort(v)
		return (v[len(v)/2] + v[(len(v)-1)/2]) / 2
	}
	fmt.Println("warmup")
	// Prime all requested n-gram pages before comparing warm sessions.
	timeForward(t, e, ids, slices.Max(lengths), 2, false)
	fmt.Println("prompt decode runs  median prompt tok/s  median decode tok/s  top IDs")
	for _, n := range lengths {
		runs := 2
		if n <= 512 {
			runs = 3
		}
		var prompt, gen []float64
		var a, b int
		for i := range runs {
			pre, dec, x, y := timeForward(t, e, ids, n, decode, false)
			if i > 0 && (a != x || b != y) {
				t.Fatalf("changed top IDs at %d tokens: %d/%d vs %d/%d", n, a, b, x, y)
			}
			a, b = x, y
			prompt = append(prompt, pre)
			gen = append(gen, dec)
		}
		fmt.Printf("%6d %6d %4d %20.2f %20.2f  %d/%d\n", n, decode, runs, median(prompt), median(gen), a, b)
	}
}

// Compare each distribution with the same model and teacher-forced text.
// Separate opens keep only one copy of the model resident at a time.
func benchmarkPrecision(t *testing.T, dir string, opts Options, text string, prefill, decode int, mode string) {
	t.Helper()
	type trial struct {
		label            string
		opts             Options
		half, fp4, int24 bool
	}
	var cases []trial
	column := "KV bits"
	switch mode {
	case "ACTIVATIONS":
		if opts.Backend != "cuda" {
			t.Fatal("activation comparison requires CUDA")
		}
		c, err := readConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		// Reload between modes. CUDA reads these switches when opening
		// the device, leaving the downloaded weights and KV format fixed.
		column = "CUDA settings"
		base := trial{label: "default", opts: opts}
		half := trial{label: "FP16 prefill", opts: opts, half: true}
		fp4 := trial{label: "FP4", opts: opts, fp4: true}
		switch {
		case c.Ink != nil:
			cases = []trial{base, half, fp4, {label: "FP16 + FP4", opts: opts, half: true, fp4: true}}
		case c.Muse != nil && c.Muse.NVFP4:
			cases = []trial{base, fp4, {label: "FP16 + FP4", opts: opts, half: true, fp4: true}}
		case c.Muse != nil:
			cases = []trial{base, {label: "INT24 decode", opts: opts, int24: true}}
		case c.Q4 != nil && opts.Bits != 0, c.M5 != nil && opts.Bits == 8:
			cases = []trial{base, half}
		default:
			t.Fatal("use Qwen4 with packed dense weights, Mistral 5 with BITS=8, Muse or Inkling")
		}
	case "WEIGHTS":
		c, err := readConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		column = "dense / expert bits"
		label := func(bits int) string {
			if bits == 0 {
				return "source"
			}
			return strconv.Itoa(bits)
		}
		switch {
		case c.Q4 != nil:
			for _, pair := range [][2]int{{0, 0}, {8, 8}, {0, 4}, {8, 4}, {4, 4}} {
				o := opts
				o.Bits, o.ExpertBits = pair[0], pair[1]
				if o.ExpertBits != 4 {
					o.ExpertGroupSize = 0
				}
				cases = append(cases, trial{label: label(pair[0]) + " / " + label(pair[1]), opts: o})
			}
		case c.M5 != nil:
			for _, bits := range []int{0, 8} {
				opts.Bits = bits
				cases = append(cases, trial{label: label(bits) + " / MXFP4", opts: opts})
			}
		default:
			t.Fatal("weight comparison requires Qwen4 or Mistral 5")
		}
	case "KV":
		for _, bits := range []int{32, 8, 4} {
			opts.KVBits = bits
			cases = append(cases, trial{label: strconv.Itoa(bits), opts: opts})
		}
	}
	if mode == "ACTIVATIONS" {
		fmt.Printf("model=%s prefill=%d decode=%d bits=%d expert_bits=%d kv_bits=%d\n", dir, prefill, decode, opts.Bits, opts.ExpertBits, opts.KVBits)
	}
	var baseline [][]float32
	fmt.Printf("%19s   top-1 agreement   mean KL (nats)   mean next-token loss (nats)\n", column)
	for idx, tc := range cases {
		if mode == "ACTIVATIONS" {
			flag := func(v bool) string {
				if v {
					return "1"
				}
				return "0"
			}
			t.Setenv("WINGMAN_CUDA_FP16", flag(tc.half))
			t.Setenv("WINGMAN_CUDA_FP4", flag(tc.fp4))
			t.Setenv("WINGMAN_CUDA_MUSE_INT24", flag(tc.int24))
		}
		e, err := Open(dir, tc.opts)
		if err != nil {
			t.Fatal(err)
		}
		ids := e.tok.Encode(text)
		if prefill+decode > min(e.limit, len(ids)) {
			e.Close()
			t.Fatal("PREFILL + DECODE must fit the benchmark input and context")
		}
		var kl, loss float64
		match := 0
		for i := range decode {
			end := prefill + i
			start := end - 1
			if i == 0 {
				start = 0
			}
			scores, err := e.fullLogits(context.Background(), ids[start:end], start)
			if err != nil {
				e.Close()
				t.Fatal(err)
			}
			if idx == 0 {
				baseline = append(baseline, slices.Clone(scores))
			}
			ref := baseline[i]
			pred, want := sample(scores, 0, nil), sample(ref, 0, nil)
			if pred < 0 || want < 0 {
				e.Close()
				t.Fatal("non-finite logits")
			}
			if pred == want {
				match++
			}
			a, b := logSumExp(ref, want), logSumExp(scores, pred)
			loss += b - float64(scores[ids[end]])
			for j, x := range ref {
				lp := float64(x) - a
				kl += math.Exp(lp) * (lp - (float64(scores[j]) - b))
			}
		}
		e.Close()
		fmt.Printf("%19s       %3d/%d          %10.6f          %10.6f\n", tc.label, match, decode, kl/float64(decode), loss/float64(decode))
	}
}
