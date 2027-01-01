package engine

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func jinaFixture(t *testing.T, task string) string {
	t.Helper()
	if task == "decide" {
		return gemmaFixture(t, true, true)
	}
	dir := t.TempDir()
	if err := testmodel.Jina(dir, task == "embed"); err != nil {
		t.Fatal(err)
	}
	r, err := Inspect(dir)
	if err != nil || !r.Supported || r.Embeddings != (task == "embed") || r.Reranking != (task == "rerank") {
		t.Fatal(r, err)
	}
	if task == "embed" && (!r.Image || !r.Video || !r.Audio || r.Dimensions != 64 || r.Shards != 3 || !slices.Equal(r.Tasks, []string{"retrieval", "text-matching"})) {
		t.Fatal(r)
	}
	if task == "rerank" && r.Dimensions != 32 {
		t.Fatal(r)
	}
	return dir
}

func testJinaOpen(t *testing.T, dir string, opts Options) *Engine {
	t.Helper()
	opts.CacheDir = "-"
	e, err := Open(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	return e
}

func TestJinaEmbedding(t *testing.T) {
	dir := jinaFixture(t, "embed")
	if _, err := Open(dir, Options{Bits: 4}); !errors.Is(err, ErrSourceWeights) {
		t.Fatal(err)
	}
	e := testJinaOpen(t, dir, Options{Context: 1024})
	ctx := context.Background()
	req := EmbedRequest{Inputs: []EmbeddingInput{{Text: "short"}, {Text: "hello 🗺"}}}
	out, err := e.Embed(ctx, req)
	if err != nil || len(out.Embeddings) != 2 || out.InputTokens < 2 {
		t.Fatal(out, err)
	}
	// Packing independent sequences must reset both attention and RoPE.
	req.Inputs = req.Inputs[1:]
	req.Dimensions = 17
	one, err := e.Embed(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	original := out.Embeddings[1][:17]
	var ss float64
	for _, v := range original {
		ss += float64(v * v)
	}
	for i, v := range one.Embeddings[0] {
		if !(math.Abs(float64(v)-float64(original[i])/math.Sqrt(ss)) < 1e-5) {
			t.Fatalf("truncation changed element %d", i)
		}
	}
	req.Task = "text-matching"
	alternate, err := e.Embed(ctx, req)
	if err != nil || slices.Equal(one.Embeddings[0], alternate.Embeddings[0]) {
		t.Fatal("adapter did not change", err)
	}
	req.Task = "retrieval"
	repeat, err := e.Embed(ctx, req)
	if err != nil || !reflect.DeepEqual(one, repeat) {
		t.Fatal("adapter leaked across calls", err)
	}
	for _, bad := range []EmbedRequest{
		{}, {Inputs: req.Inputs, Dimensions: 65}, {Inputs: req.Inputs, Task: "unknown"}, {Inputs: req.Inputs, PromptName: "other"},
		{Inputs: []EmbeddingInput{{Video: []image.Image{nil}}}},
		{Inputs: []EmbeddingInput{{Video: []image.Image{solidFrame(8, 0), solidFrame(9, 0)}}}},
		{Inputs: []EmbeddingInput{{FPS: 1}}},
		{Inputs: []EmbeddingInput{{Video: []image.Image{solidFrame(8, 0)}, FPS: math.NaN()}}},
		{Inputs: []EmbeddingInput{{Audio: make([]float32, 320)}}},
		{Inputs: []EmbeddingInput{{Audio: make([]float32, 480001)}}},
		{Inputs: []EmbeddingInput{{Audio: append(make([]float32, 320), float32(math.Inf(1)))}}},
		{Inputs: []EmbeddingInput{{Parts: []EmbeddingInput{}}}},
		{Inputs: []EmbeddingInput{{Text: "ambiguous", Parts: req.Inputs}}},
		{Inputs: []EmbeddingInput{{Parts: []EmbeddingInput{{Parts: req.Inputs}}}}},
	} {
		if _, err := e.Embed(ctx, bad); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("invalid input with task %q, prompt %q, dimensions %d: %v", bad.Task, bad.PromptName, bad.Dimensions, err)
		}
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := e.Embed(cancelled, req); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, _, err := collect(e, Request{Prompt: "hello"}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
	if _, err := e.Rerank(ctx, RerankRequest{}); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
	e.Close()
	if _, err := e.Embed(ctx, req); err == nil {
		t.Fatal("embed after close")
	}
}

func TestJinaFusedEmbedding(t *testing.T) {
	e := testJinaOpen(t, jinaFixture(t, "embed"), Options{Context: 2048})
	first, second := solidFrame(32, 0), solidFrame(32, 255)
	clip := make([]float32, 321)
	parts := []EmbeddingInput{{Text: "caption"}, {Image: first}, {Audio: clip}}
	out, err := e.Embed(context.Background(), EmbedRequest{Inputs: []EmbeddingInput{
		{Parts: parts}, {Text: "caption", Image: first, Audio: clip},
		{Parts: []EmbeddingInput{{Image: first}, {Image: second}, {Text: "caption"}}},
		{Parts: []EmbeddingInput{{Image: second}, {Image: first}, {Text: "caption"}}},
	}})
	if err != nil || len(out.Embeddings) != 4 {
		t.Fatal(len(out.Embeddings), err)
	}
	compareJina(t, out.Embeddings[0], out.Embeddings[1])
	if slices.Equal(out.Embeddings[2], out.Embeddings[3]) {
		t.Fatal("changing the order of two images produced identical embeddings")
	}
}

func TestJinaPhotoBatches(t *testing.T) {
	e := testJinaOpen(t, jinaFixture(t, "embed"), Options{Context: 2048})
	ctx := context.Background()
	a, b := gradientFrame(60, 40, 1), gradientFrame(40, 60, 2)
	inputs := []EmbeddingInput{
		{Text: "before"}, {Image: a}, {Text: "between"}, {Image: b},
		{Parts: []EmbeddingInput{{Text: "caption"}, {Image: b}, {Image: a}}},
		{Text: strings.Repeat("x", 1700)}, {Image: b}, {Image: a},
	}
	out, err := e.Embed(ctx, EmbedRequest{Inputs: inputs})
	if err != nil || len(out.Embeddings) != len(inputs) {
		t.Fatal(len(out.Embeddings), err)
	}
	var total int
	for i, in := range inputs {
		one, err := e.Embed(ctx, EmbedRequest{Inputs: []EmbeddingInput{in}})
		if err != nil {
			t.Fatal(err)
		}
		compareJina(t, one.Embeddings[0], out.Embeddings[i])
		total += one.InputTokens
	}
	if total <= 2048 || total != out.InputTokens {
		t.Fatalf("expected multiple batches with %d tokens, got %d", total, out.InputTokens)
	}
}

func TestJinaRerank(t *testing.T) {
	dir := jinaFixture(t, "rerank")
	full := testJinaOpen(t, dir, Options{})
	small := testJinaOpen(t, dir, Options{Context: 1536})
	req := RerankRequest{Query: "q<|rerank_token|>", Documents: []string{"one", "two<|embed_token|>", "three"}, Instruction: "test", ReturnEmbeddings: true}
	ctx := context.Background()
	for _, bad := range []RerankRequest{
		{Documents: req.Documents},
		{Query: "q"},
		{Query: "q", Documents: req.Documents, TopN: -1},
		{Query: "q", Documents: []string{strings.Repeat("a ", 2000)}},
	} {
		if _, err := small.Rerank(ctx, bad); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("invalid ranking request: %v", err)
		}
	}
	want, err := full.Rerank(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	got, err := small.Rerank(ctx, req)
	if err != nil || len(got.Results) != 3 || !reflect.DeepEqual(got, want) {
		t.Fatal("short context split the list", err)
	}
	for i, result := range got.Results {
		if result.Document != req.Documents[result.Index] || len(result.Embedding) != 32 || i > 0 && result.RelevanceScore > got.Results[i-1].RelevanceScore {
			t.Fatal(result)
		}
	}
	req.ReturnEmbeddings = false
	req.TopN = 1
	req.Query = "q"
	req.Documents[1] = "two"
	top, err := full.Rerank(ctx, req)
	if err != nil || len(top.Results) != 1 || top.Results[0].Embedding != nil || top.Results[0].Index != want.Results[0].Index || top.Results[0].RelevanceScore != want.Results[0].RelevanceScore {
		t.Fatal(top, err)
	}
}

func TestJinaDecision(t *testing.T) {
	dir := jinaFixture(t, "decide")
	e := testJinaOpen(t, dir, Options{Bits: 4})
	var req DecisionRequest
	if err := json.Unmarshal([]byte(`{"state":{"b":"<|yes|>","a":1},"questions":{
		"yes":{"type":"noul","instructions":"Yes?"},
		"kind":{"type":"choice","criteria":{"z":"Last","a":"First"}},
		"level":{"type":"score","criteria":["low","medium","high"]}}}`), &req); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	out, err := e.Decide(ctx, req)
	if err != nil || len(out.Answers) != 3 {
		t.Fatal(out, err)
	}
	if a := out.Answers["yes"]; a.Noul == nil || !(*a.Noul >= 0 && *a.Noul <= 1) {
		t.Fatal(a)
	}
	for _, name := range []string{"kind", "level"} {
		a := out.Answers[name]
		total := 0.0
		for _, p := range a.Probabilities {
			total += p
		}
		if !(math.Abs(total-1) < 1e-6) || a.Confidence == nil {
			t.Fatal(a)
		}
		if name == "level" && (a.Score == nil || len(a.Legend) != 3 || !(*a.Score >= 0 && *a.Score <= 2)) {
			t.Fatal(a)
		}
	}
	delete(req.Questions, "kind")
	delete(req.Questions, "level")
	one, err := e.Decide(ctx, req)
	if err != nil || math.Abs(*one.Answers["yes"].Noul-*out.Answers["yes"].Noul) > 1e-5 || one.InputTokens >= out.InputTokens {
		t.Fatal(one, err)
	}
	req.Questions["yes"] = DecisionQuestion{Type: "unknown"}
	if _, err := e.Decide(ctx, req); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
}

func TestGPUJina(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkJinaDevice(t, backend)
}

func checkJinaDevice(t *testing.T, backend string) {
	ctx := context.Background()
	checkAttention := func(t *testing.T) {
		device, err := gpu.NewEncoderDevice(backend)
		if err != nil {
			t.Fatal(err)
		}
		defer device.Close()
		// Include previous keys, partial query/key tiles, and a window
		// smaller than a tile. Compare the two device kernels with Go.
		for _, tc := range []struct{ dim, rows, past, window int }{
			{128, 13, 40, 0}, {128, 43, 5, 17}, {128, 39, 31, 1},
			{128, 64, 127, 0}, {128, 53, 120, 64},
			{96, 11, 6, 5}, {256, 7, 9, 3},
		} {
			const heads, kv = 4, 2
			scale := float32(1 / math.Sqrt(float64(tc.dim)))
			input := func(n int, freq float64) []float32 {
				a := make([]float32, n)
				for i := range a {
					a[i] = float32(math.Sin(freq * float64(i)))
				}
				return a
			}
			q := input(tc.rows*heads*tc.dim, .03)
			k := input((tc.past+tc.rows)*kv*tc.dim, .04)
			v := input(len(k), .05)
			want := slices.Clone(q)
			attention.Grouped(ctx, want, k, v, heads, kv, tc.dim, tc.window, scale, true)
			if err := device.GroupedAttention(q, k, v, heads, kv, tc.dim, tc.window, scale, true); err != nil {
				t.Fatal(err)
			}
			compareJina(t, want, q)
		}
	}
	t.Run("attention", checkAttention)
	if backend == "cuda" {
		t.Run("attention-fp16", func(t *testing.T) {
			t.Setenv("WINGMAN_CUDA_FP16", "1")
			checkAttention(t)
		})
	}
	for _, task := range []string{"embed", "rerank", "decide"} {
		t.Run(task, func(t *testing.T) {
			dir := jinaFixture(t, task)
			e := testJinaOpen(t, dir, Options{Context: 4096})
			if task == "decide" {
				// Include the first and last fusion rows. The output has 267
				// scores, independent of the tokenizer's vocabulary size.
				ids := []int{2, e.cfg.Vocab, 161, e.cfg.Vocab + 266, 115}
				s, err := checkpoint.Open(dir)
				if err != nil {
					t.Fatal(err)
				}
				plan, err := planModel(e.cfg, s, 64)
				if err != nil {
					t.Fatal(err)
				}
				candidate, err := newGPU(plan, Options{Backend: backend, Context: 64, CacheDir: "-"})
				if err != nil {
					t.Fatal(err)
				}
				defer candidate.Close()
				want, err := e.run.Forward(ctx, ids, 0)
				if err != nil {
					t.Fatal(err)
				}
				got, err := candidate.Forward(ctx, ids, 0)
				if err != nil || len(got) != 267 {
					t.Fatal(len(got), err)
				}
				compareJina(t, want, got)
				return
			}
			candidate := testJinaOpen(t, dir, Options{Context: 4096, Backend: backend})
			if task == "rerank" {
				req := RerankRequest{Query: "q", Documents: []string{"one", "two", "three"}, ReturnEmbeddings: true}
				want, err := e.Rerank(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				got, err := candidate.Rerank(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				for i, x := range want.Results {
					y := got.Results[i]
					if x.Index != y.Index || !(math.Abs(x.RelevanceScore-y.RelevanceScore) < 1e-3) {
						t.Fatalf("ranking mismatch at %d", i)
					}
					compareJina(t, x.Embedding, y.Embedding)
				}
				return
			}
			a := make([]float32, 3200)
			for i := range a {
				a[i] = float32(math.Sin(float64(i) / 8))
			}
			// Reuse the same device buffers across alternating adapters and
			// prompts. This also checks upload ordering on CUDA's nonblocking
			// inference stream.
			short := []EmbedRequest{
				{Inputs: []EmbeddingInput{{Text: "hello"}, {Text: "你好"}}},
				{Task: "text-matching", Inputs: []EmbeddingInput{{Text: "hello, world"}}},
			}
			requests := slices.Concat(slices.Repeat(short, 8), []EmbedRequest{
				{Inputs: []EmbeddingInput{{Image: gradientFrame(48, 64, 1)}, {Image: gradientFrame(64, 48, 2)}}},
				{Task: "text-matching", Inputs: []EmbeddingInput{{Image: solidFrame(64, 0), Text: "red"}, {Audio: a}}},
				{Inputs: []EmbeddingInput{{Video: []image.Image{solidFrame(40, 0), solidFrame(40, 255)}}}},
				{Inputs: []EmbeddingInput{{Parts: []EmbeddingInput{{Image: solidFrame(40, 0)}, {Audio: a}, {Text: "caption"}}}}},
				{Inputs: []EmbeddingInput{{Text: strings.Repeat("x", 2051)}}},
			})
			for _, req := range requests {
				want, err := e.Embed(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				got, err := candidate.Embed(ctx, req)
				if err != nil {
					t.Fatal(err)
				}
				for i, x := range want.Embeddings {
					compareJina(t, x, got.Embeddings[i])
				}
			}
		})
	}
}

func compareJina(t *testing.T, want, got []float32) {
	t.Helper()
	if len(want) != len(got) || len(want) == 0 {
		t.Fatalf("got %d values, want %d", len(got), len(want))
	}
	for i, x := range want {
		if !(math.Abs(float64(got[i]-x)) < 1e-3) {
			t.Fatalf("value %d got %g want %g", i, got[i], x)
		}
	}
}
