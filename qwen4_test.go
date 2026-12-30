package engine

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/clipstral"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func qFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Random(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestQwenExpertBits(t *testing.T) {
	dir := qFixture(t)
	report, err := Inspect(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		dense, expert, group int
		bytes                int64
	}{
		{0, 4, 0, report.WeightBytesSourceExperts4},
		{8, 4, 0, report.WeightBytes8Experts4},
		{8, 0, 0, report.WeightBytes8},
		{4, 0, 0, report.WeightBytes4},
		{4, 0, 32, report.WeightBytes4},
		{4, 0, 64, report.WeightBytes4ExpertGroup64},
	} {
		e, err := Open(dir, Options{Bits: tc.dense, ExpertBits: tc.expert, ExpertGroupSize: tc.group, CacheDir: "-"})
		if err != nil {
			t.Fatal(err)
		}
		cpu := e.run.(*cpuRunner)
		var size int64
		routed := 0
		for b, w := range cpu.weights {
			bits := tc.dense
			if strings.Contains(b.Name, ".experts.") {
				routed++
				if tc.expert != 0 {
					bits = tc.expert
				}
			} else if b.Keep {
				bits = 0
			}
			if !b.Tensor.Packed(bits) {
				bits = 0
			}
			if w.Bits != bits {
				t.Fatalf("dense %d expert %d, %s packed to %d bits, want %d", tc.dense, tc.expert, b.Name, w.Bits, bits)
			}
			size += int64(len(w.Data))
		}
		for b := range cpu.values {
			if b.Vector {
				size += int64(b.N) * 4
			}
		}
		e.Close()
		if routed != 4 || size != tc.bytes {
			t.Fatalf("dense %d expert %d, %d routed tensors, %d bytes, report said %d", tc.dense, tc.expert, routed, size, tc.bytes)
		}
	}
	if report.WeightBytes4ExpertGroup64 >= report.WeightBytes4 {
		t.Fatal("64-value groups did not save memory")
	}
	for _, opt := range []Options{
		{ExpertBits: -1}, {ExpertBits: 3},
		{ExpertCacheBytes: -1, Backend: "cuda"}, {ExpertCacheBytes: 512 << 20, Backend: "cpu"},
		{Bits: 4, ExpertGroupSize: 48}, {Bits: 4, ExpertBits: 8, ExpertGroupSize: 64},
		{ExpertGroupSize: 64},
	} {
		if _, err := Open(dir, opt); err == nil {
			t.Fatalf("accepted %+v", opt)
		}
	}
	if _, err := Open(museFixture(t), Options{ExpertCacheBytes: 512 << 20, Backend: "metal"}); err == nil || !strings.Contains(err.Error(), "offloading") {
		t.Fatalf("expected unsupported expert cache on Muse: %v", err)
	}
	if _, err := Open(museFixture(t), Options{Bits: 4, ExpertGroupSize: 64}); err == nil {
		t.Fatal("accepted expert group size on Muse")
	}
	if _, err := Open(museFixture(t), Options{ExpertBits: 4}); err == nil {
		t.Fatal("accepted expert override on Muse")
	}
}

func TestGPUExpertBudget(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend != "metal" && backend != "cuda" {
		t.Skip("run task test-gpu")
	}
	// The fixture has two layers of four 64-by-64 gate/up/down triples.
	const layer = 4 * 3 * 64 * 64 / 64 * 40
	for _, budget := range []int64{0, layer + 7, 2 * layer} {
		e := fixture(t, Options{Backend: backend, Bits: 8, ExpertBits: 4, ExpertCacheBytes: budget, CacheDir: "-"})
		r := Request{Messages: []Message{{Role: "user", Text: "hello"}}, MaxTokens: 4}
		text, end, err := collect(e, r)
		if err != nil || text != "OK" || end.Finish != EndTurn {
			t.Fatalf("budget %d got %q %+v %v", budget, text, end, err)
		}
		s := e.ExpertCacheStats()
		offloaded := budget == layer+7
		wantDevice := int64(2 * layer)
		if offloaded {
			wantDevice = layer
		}
		if s.WeightBytes != 2*layer || s.DeviceBytes != wantDevice ||
			(s.UploadBytes > 0) != offloaded || (s.Misses > 0) != offloaded {
			t.Fatalf("budget %d, stats %+v", budget, s)
		}
		e.Close()
		if s != e.ExpertCacheStats() {
			t.Fatal("lost expert stats on close")
		}
	}
}

// A popular expert can fill a 32-slot tile and spill into a short one.
// Vary the tail size and require bitwise stability across dispatches.
func checkRepeatRoutes(t *testing.T, backend string) {
	t.Helper()
	e, err := Open(qFixture(t), Options{Backend: backend, Bits: 4, CacheDir: "-"})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ids := make([]int, 293)
	for i := range ids {
		ids[i] = (i*13 + 65) % 251
	}
	for _, n := range []int{71, 139, 197, len(ids)} {
		run := func() []float32 {
			t.Helper()
			out, err := e.run.Forward(context.Background(), ids[:n], 0)
			if err != nil {
				t.Fatal(err)
			}
			return out
		}
		want := slices.Clone(run())
		for i := range 8 {
			if !slices.Equal(run(), want) {
				t.Fatalf("routed logits changed for prompt length %d on repeat %d", n, i+1)
			}
		}
	}
}

func TestBatchedNgrams(t *testing.T) {
	dir := qFixture(t)
	e, err := Open(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	table := e.run.(*cpuRunner).p.Table.NewSession()
	// Exercise serial reads, a full 128-reader batch, EOS resets and
	// partial batches starting with a non-empty history.
	ids := []int{10, 36, 52, 257, 11, 99, 123, 83, 92, 100, 111, 70, 64, 17, 8}
	for i := len(ids); i < 1027; i++ {
		ids = append(ids, (71*i)%258)
	}
	width := e.cfg.Hidden
	want := make([]float32, len(ids)*width)
	for i := range ids {
		if err := table.Fetch(want[i*width:][:width], ids[i:i+1], i); err != nil {
			t.Fatal(err)
		}
	}
	for _, size := range []int{4, 7, 128, 1024} {
		got := make([]float32, len(want))
		for i := 0; i < len(ids); i += size {
			end := min(i+size, len(ids))
			if err := table.Fetch(got[i*width:end*width], ids[i:end], i); err != nil {
				t.Fatal(err)
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("batch %d changed lexical rows", size)
		}
	}
}

func TestNgramRewind(t *testing.T) {
	e, err := Open(qFixture(t), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	table := e.run.(*cpuRunner).p.Table.NewSession()
	fetch := func(pos int, ids ...int) []float32 {
		t.Helper()
		out := make([]float32, len(ids)*e.cfg.Hidden)
		if err := table.Fetch(out, ids, pos); err != nil {
			t.Fatal(err)
		}
		return out
	}
	// An EOS clears both history entries. It can be either part of the
	// accepted prefix or discarded along with later provisional tokens.
	block := []int{65, 70, e.cfg.EOS, 86}
	for used := 1; used < len(block); used++ {
		fetch(0, 15, 33)
		table.Checkpoint(true)
		fetch(2, block[:used]...)
		want := fetch(2+used, 16, 32)
		table.Checkpoint(false)
		fetch(2, block...)
		table.Rewind(len(block) - used)
		if got := fetch(2+used, 16, 32); !slices.Equal(got, want) {
			t.Fatalf("incorrect lexical state after accepting %d tokens", used)
		}
		table.Checkpoint(false)
		after := fetch(2, 19)
		fetch(0, 15, 33)
		if !slices.Equal(after, fetch(2, 19)) {
			t.Fatal("rewinding changed the saved prompt")
		}
	}
}

func TestQwen4(t *testing.T) {
	dir := qFixture(t)
	r, err := Inspect(dir)
	if err != nil || !r.Supported || r.KVBytesPerToken != 272 || r.DiskEmbeddingBytes != 2048 || r.ContextLimit != 512 || r.WeightBytes4 >= r.WeightBytes8 {
		t.Fatalf("%+v %v", r, err)
	}
	if _, err := Open(dir, Options{Context: 513}); err == nil {
		t.Fatal("oversized context allowed")
	}
	for _, bits := range []int{0, 4, 8} {
		e, err := Open(dir, Options{Bits: bits, CacheDir: t.TempDir()})
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		tok, err := e.encode(Request{Messages: []Message{{Role: "user", Text: "hello"}}})
		if err != nil || !slices.Equal(tok[len(tok)-2:], []int{258, 259}) {
			t.Fatal(tok, err)
		}
		ids := []int{10, 65, 79, 257, 122, 7, 44, 9, 108, 110, 42, 124}
		run := func(ids []int, pos int) []float32 {
			logits, err := e.run.Forward(context.Background(), ids, pos)
			if err != nil {
				t.Fatal(err)
			}
			return slices.Clone(logits)
		}
		want := run(ids, 0)
		if len(want) != 268 || math.IsNaN(float64(want[0])) || want[0] == 0 {
			t.Fatal("invalid logits")
		}
		for _, cut := range []int{1, 4, 9, 11} {
			run(ids[:cut], 0)
			if !slices.Equal(want, run(ids[cut:], cut)) {
				t.Fatalf("state differs after split at %d", cut)
			}
		}
		r := Request{Prompt: "hello", MaxTokens: 1}
		a, _, err := collect(e, r)
		if err != nil {
			t.Fatal(err)
		}
		if b, end, err := collect(e, r); err != nil || a != b || end.CachedTokens != end.InputTokens {
			t.Fatal("stale recurrent state", a, b, end, err)
		}
	}
}

func checkQ4Device(t *testing.T, backend string, tol float64) {
	t.Helper()
	checkFixture(t, qFixture(t), backend, tol, []int{0, 4, 8})
	dir := t.TempDir()
	if err := testmodel.Wide(dir); err != nil {
		t.Fatal(err)
	}
	checkFixture(t, dir, backend, tol, []int{4})
	t.Run("expert-group-64", func(t *testing.T) {
		opts := Options{Bits: 4, ExpertGroupSize: 64, CacheDir: t.TempDir()}
		ref, err := Open(dir, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer ref.Close()
		snap, err := checkpoint.Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		program, err := planModel(ref.cfg, snap, ref.limit)
		if err != nil {
			t.Fatal(err)
		}
		opts.Backend, opts.Context = backend, ref.limit
		device, err := newGPU(program, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer device.Close()
		checkDevice(t, device, ref.run, ref.cfg, opts.Bits, tol, 32)
	})
}
func checkFixture(t *testing.T, dir, backend string, tol float64, precisions []int) {
	t.Helper()
	snap, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, bits := range precisions {
		for _, kv := range []int{32, 8, 4} {
			if bits != 4 && kv != 32 {
				continue
			}
			t.Run(fmt.Sprintf("%s-weights%d-kv%d", backend, bits, kv), func(t *testing.T) {
				ref, err := Open(dir, Options{Bits: bits, KVBits: kv, CacheDir: "-"})
				if err != nil {
					t.Fatal(err)
				}
				program, err := planModel(ref.cfg, snap, ref.limit)
				if err != nil {
					t.Fatal(err)
				}
				if err := program.PackKV(kv); err != nil {
					t.Fatal(err)
				}
				device, err := newGPU(program, Options{Backend: backend, Bits: bits, KVBits: kv, Context: ref.limit})
				if err != nil {
					t.Fatal(err)
				}
				threshold := tol
				// A rounding boundary in packed KV can propagate through
				// all three passes in Inkling. Keep the strict scalar
				// tolerance on the unquantized reference.
				if kv != 32 && ref.cfg.Ink != nil {
					threshold = max(threshold, 1e-3)
					if backend == "cuda" && os.Getenv("WINGMAN_CUDA_GROUPED") != "0" {
						threshold = 0.02
					}
				}
				// A one-step rounding difference in the INT8 cache can
				// reach later Gemma attention layers. checkDevice also
				// bounds the KL divergence of the whole distribution.
				if kv == 8 && ref.cfg.Gemma != nil {
					threshold = 0.01
				}
				checkDevice(t, device, ref.run, ref.cfg, bits, threshold, kv)
				if bits == 4 {
					plan := ref.run.(*cpuRunner).p
					checkPrefix(t, &Engine{cfg: ref.cfg, run: device, limit: ref.limit, window: plan.Window, slots: plan.Slots})
				}
				ref.Close()
				device.Close()
			})
		}
	}
}

// TestPretrained runs against the pinned snapshot only on explicit request.
// The token sequence comes from Qwen's README-tokenizer.md example.
func TestPretrained(t *testing.T) {
	dir := os.Getenv("WINGMAN_TEST_MODEL")
	if dir == "" {
		t.Skip("run task test-model after task download")
	}
	opts := modelOptions(t, os.Getenv("WINGMAN_TEST_GPU"))
	model, err := Open(dir, generationOptions(t, opts))
	if err == ErrImageModel {
		testImageModel(t, dir)
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if model.Task() == "speech" || model.Task() == "transcribe" {
		testSpeechModel(t, model)
		return
	}
	if model.cfg.Type == clipstral.Architecture {
		testClipstralModel(t, model)
		return
	}
	if model.cfg.Jina != "" {
		testJinaModel(t, model)
		return
	}
	if model.cfg.Gemma != nil {
		testGemmaModel(t, model)
		return
	}
	if model.cfg.Ink != nil {
		ids, err := model.encode(Request{Messages: []Message{{Role: "user", Text: "Hello, world!"}}})
		want := []int{200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 32269, 11, 150770, 0, 200010}
		if err != nil || !slices.Equal(ids, want) {
			t.Fatalf("Inkling tokenization: %v %v", ids, err)
		}
	} else if model.cfg.M5 != nil {
		ids, err := model.encode(Request{Prompt: "Hello, world!"})
		if err != nil || !slices.Equal(ids, []int{1, 21424, 1044, 7451, 1033}) {
			t.Fatalf("Tekken tokenization: %v %v", ids, err)
		}
	} else if model.cfg.Muse != nil {
		ids, err := model.encode(Request{Prompt: "Hello, world!"})
		if err != nil || !slices.Equal(ids, []int{200000, 19873, 24, 3817, 13}) {
			t.Fatalf("Muse tokenization: %v %v", ids, err)
		}
	} else {
		ids, err := model.encode(Request{Thinking: true, Messages: []Message{{Role: "user", Text: "Write a Python function to merge two sorted linked lists. <think>"}}})
		want := []int{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068}
		if err != nil || !slices.Equal(ids, want) {
			t.Fatalf("tokenization: %v %v", ids, err)
		}
	}
	// Mistral can emit a private reasoning block before the answer.
	budget := 6
	if model.cfg.M5 != nil || model.cfg.Ink != nil {
		budget = 1024
	}
	text, end, err := collect(model, Request{Messages: []Message{{Role: "user", Text: "What is the capital of France? Reply with one word."}}, MaxTokens: budget})
	t.Logf("reply %q, %d input, %d output, finish %s", text, end.InputTokens, end.OutputTokens, end.Finish)
	if model.draftTokens > 0 {
		t.Logf("accepted %d of %d proposals over %d checks", end.Speculation.Accepted, end.Speculation.Proposed, end.Speculation.Verifications)
		if end.OutputTokens > 1 && end.Speculation.Verifications == 0 {
			t.Error("no speculative tokens verified")
		}
	}
	if err != nil || strings.TrimSpace(text) != "Paris" || end.Finish != EndTurn {
		t.Fatalf("unexpected completion %q, finish %s: %v", text, end.Finish, err)
	}
	if model.draftTree && model.draftTokens > 1 {
		checkTreeLogits(t, model)
	}
}
