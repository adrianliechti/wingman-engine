package engine

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestInspect(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	r, err := Inspect(dir)
	if err != nil || !r.Supported || r.Shards != 2 || r.KVBytesPerToken != 272 || r.WeightBytes4 >= r.WeightBytes8 || r.DiskEmbeddingBytes != 2048 {
		t.Fatalf("report %+v, err %v", r, err)
	}
	cfg := filepath.Join(dir, "config.json")
	if err := os.WriteFile(cfg, []byte(`{"model_type":"qwen4_moe","text_config":{"hidden_size":2048}}`), 0644); err != nil {
		t.Fatal(err)
	}
	checkUnsupported := func(arch string) {
		t.Helper()
		r, err := Inspect(dir)
		if err != nil || r.Supported || !strings.Contains(r.Reason, arch) {
			t.Fatalf("report %+v, err %v", r, err)
		}
		if _, err := Open(dir, Options{Bits: 4}); err == nil || !strings.Contains(err.Error(), arch) {
			t.Fatalf("missing architecture error: %v", err)
		}
	}
	checkUnsupported("qwen4_moe")
	if err := os.Rename(cfg, filepath.Join(dir, "params.json")); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(filepath.Join(dir, "model.safetensors.index.json"), filepath.Join(dir, "consolidated.safetensors.index.json")); err != nil {
		t.Fatal(err)
	}
	checkUnsupported("mistral")
}

func fixture(t *testing.T, opt Options) *Engine {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	m, err := Open(dir, opt)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	return m
}

func collect(e *Engine, r Request) (string, Chunk, error) {
	var out strings.Builder
	for chunk, err := range e.Generate(context.Background(), r) {
		if err != nil {
			return "", Chunk{}, err
		}
		if chunk.Finish != "" {
			return out.String(), chunk, nil
		}
		out.WriteString(chunk.Text)
	}
	return "", Chunk{}, errors.New("no terminal chunk")
}

func TestGeneration(t *testing.T) {
	for _, bits := range []int{0, 4, 8} {
		e := fixture(t, Options{Bits: bits, CacheDir: t.TempDir()})
		r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, MaxTokens: 4}
		text, end, err := collect(e, r)
		if err != nil || text != "OK" || end.Finish != EndTurn || end.InputTokens != 63 || end.OutputTokens != 3 || end.CachedTokens != 0 {
			t.Fatalf("bits=%d got %q %+v %v", bits, text, end, err)
		}
		r.Stop = []string{"OK"}
		text, end, err = collect(e, r)
		if err != nil || text != "" || end.Stop != "OK" || end.Finish != StopSequence || end.CachedTokens != end.InputTokens {
			t.Fatalf("split stop %q %+v %v", text, end, err)
		}
		r.Stop = []string{"OLD"}
		r.MaxTokens = 1
		text, end, err = collect(e, r)
		if err != nil || text != "O" || end.Finish != MaxTokens {
			t.Fatalf("flush %q %+v %v", text, end, err)
		}
		r.Messages[0].Text = "branch"
		r.MaxTokens = 5
		text, end, err = collect(e, r)
		if err != nil || text != "OK" || end.CachedTokens != 0 {
			t.Fatalf("branch %q %+v %v", text, end, err)
		}
	}
}

func TestCancellationAndClose(t *testing.T) {
	e := fixture(t, Options{Context: 64})
	r := Request{Messages: []Message{{Role: "user", Text: "hello"}}}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	for _, err := range e.Generate(ctx, r) {
		if err != nil {
			t.Fatal(err)
		}
		cancel()
		for _, err := range e.Generate(ctx, r) {
			if !errors.Is(err, context.Canceled) {
				t.Fatal(err)
			}
		}
		break
	}
	text, end, err := collect(e, r)
	if text != "O" || end.Finish != ContextLimit || err != nil {
		t.Fatal(text, end, err)
	}
	for _, r := range []Request{{}, {Prompt: strings.Repeat("a", 64)}, {Prompt: "t", Stop: []string{""}}, {Prompt: "a", MaxTokens: -1}} {
		if _, _, err = collect(e, r); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(r, err)
		}
	}
	e.Close()
	if _, _, err = collect(e, r); err == nil {
		t.Fatal("generated after close")
	}
}

func TestConcurrentGeneration(t *testing.T) {
	e := fixture(t, Options{SessionCacheBytes: 32 << 20})
	var wg sync.WaitGroup
	for i := range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			key := strings.Repeat("x", i+1)
			r := Request{Messages: []Message{{Role: "user", Text: key}}, Cache: CacheControl{Key: key}}
			for pass := range 2 {
				text, end, err := collect(e, r)
				if err != nil || text != "OK" || end.CachedTokens != pass*end.InputTokens {
					t.Errorf("%q %+v %v", text, end, err)
				}
			}
		}()
	}
	wg.Wait()
}

func TestOutput(t *testing.T) {
	for _, tc := range []struct{ s, text, rest, hit string }{
		{"abSTOP!", "ab", "", "STOP"}, {"abST", "ab", "ST", ""}, {"滴\xc3", "滴", "\xc3", ""}, {"\xc3\xb6", "ö", "", ""}, {"zSTOPLONG", "z", "", "STOP"},
	} {
		x, y, z := splitOutput(tc.s, []string{"STOP", "STOPLONG"})
		if x != tc.text || y != tc.rest || z != tc.hit {
			t.Errorf("%q: %q %q %q", tc.s, x, y, z)
		}
	}
}

// Explicit opt-in keeps device failures visible in hardware test runs.
func TestGPU(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu on a machine with GPU access")
	}
	if backend != "metal" && backend != "cuda" {
		t.Fatal("expected metal or cuda")
	}
	checkPredictors(t, backend)
	t.Run("repeat-routes", func(t *testing.T) { checkRepeatRoutes(t, backend) })
	checkQ4Device(t, backend, 1e-3)
	checkMistralDevice(t, backend)
	t.Run("inkling", func(t *testing.T) {
		dir := inklingFixture(t)
		checkFixture(t, dir, backend, 1e-3, []int{4})
		if backend == "cuda" {
			t.Run("direct", func(t *testing.T) {
				t.Setenv("WINGMAN_CUDA_GROUPED", "0")
				checkFixture(t, dir, backend, 1e-3, []int{4})
			})
		}
	})
	checkFixture(t, museFixture(t), backend, 1e-3, []int{4})
	checkFixture(t, nvFixture(t), backend, 1e-3, []int{4})
}

func checkDevice(t *testing.T, device, ref graph.Executor, cfg config, bits int, tolerance float64, kv int) {
	t.Helper()
	// Compare complete model logits, including Muse's output scaling.
	cpu, gpu := Engine{cfg: cfg, run: ref}, Engine{cfg: cfg, run: device}
	// Cross two 32-token chunks, then continue from a nonaligned position.
	// This exercises the no-logits path, a partial matrix tile, persistent
	// convolution and pooled keys, and a subsequent single-token decode.
	prompt := make([]int, 87)
	for i := range prompt {
		prompt[i] = (i*13 + 65) % 251
	}
	prompt[31] = 257 // EOS also resets the lexical history.
	for _, step := range []struct {
		pos int
		ids []int
	}{
		{0, []int{65, 66, 67, 10}}, {4, []int{79}},
		{0, prompt[:75]}, {75, prompt[75:86]}, {86, prompt[86:]},
		{0, prompt[:32]}, {32, prompt[32:33]},
	} {
		want, err := cpu.fullLogits(context.Background(), step.ids, step.pos)
		if err != nil {
			t.Fatal(err)
		}
		got, err := gpu.fullLogits(context.Background(), step.ids, step.pos)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) == 0 || len(got) != len(want) {
			t.Fatalf("%s bits=%d got %d logits, want %d", cfg.Type, bits, len(got), len(want))
		}
		var maxDiff, sq float64
		for i, v := range got {
			diff := math.Abs(float64(v - want[i]))
			maxDiff = max(maxDiff, diff)
			sq += diff * diff
			if !(diff < tolerance) && kv == 32 {
				t.Fatalf("%s bits=%d position=%d count=%d logit %d got %g want %g", cfg.Type, bits, step.pos, len(step.ids), i, v, want[i])
			}
		}
		if (cfg.Ink != nil || cfg.Gemma != nil) && kv != 32 {
			// A half-step in a packed cache can round in opposite
			// directions after batched BF16 projections. Compare the
			// entire resulting distribution as well as its worst row.
			wantZ, gotZ := logSumExp(want, 0), logSumExp(got, 0)
			var kl float64
			for i, x := range want {
				a := float64(x) - wantZ
				kl += math.Exp(a) * (a - float64(got[i]) + gotZ)
			}
			if !(kl < 1e-5) {
				t.Errorf("KV%d at %d: KL = %g", kv, step.pos, kl)
			}
		}
		if !(maxDiff < tolerance) {
			t.Errorf("kv=%d pos=%d n=%d max=%g rms=%g", kv, step.pos, len(step.ids), maxDiff, math.Sqrt(sq/float64(len(got))))
		}
	}
}
