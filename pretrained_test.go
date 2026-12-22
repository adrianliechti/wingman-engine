package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/audio"
)

// testdata/speech.wav is Chatterbox's built-in voice with greedy decoding,
// seed zero and the reference Perth watermark, resampled to 16 kHz PCM16.
// Each checkpoint can run independently without network access.
func testSpeechModel(t *testing.T, e *Engine) {
	t.Helper()
	ctx := context.Background()
	data, err := os.ReadFile("testdata/speech.wav")
	if err != nil {
		t.Fatal(err)
	}
	wav, err := DecodeWAV(data, TranscriptionSampleRate, 3*TranscriptionSampleRate)
	if err != nil {
		t.Fatal(err)
	}
	if e.Task() == "transcribe" {
		tr, err := e.Transcribe(ctx, TranscribeRequest{Audio: wav, Timestamps: true})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%+v", tr)
		if tr.Text != "The train to Paris leaves at 9." || tr.Language != "en" || tr.Duration != 2.36 ||
			len(tr.Segments) != 1 || tr.Segments[0].Start != 0 || tr.Segments[0].End < 2 || tr.Segments[0].End > tr.Duration || tr.Segments[0].Text != tr.Text {
			t.Fatal("unexpected transcription or segment timing")
		}
		plain, err := e.Transcribe(ctx, TranscribeRequest{Audio: wav, Language: "en", Prompt: "The train station."})
		if err != nil || len(plain.Segments) != 0 || !strings.Contains(plain.Text, "Paris") {
			t.Fatalf("prompted plain transcript: %+v %v", plain, err)
		}
		return
	}
	// Condition on a synthetic voice first. Its prompt must not become
	// part of the next request's built-in prefix.
	reference := audio.Resample(slices.Repeat(wav, 3), TranscriptionSampleRate, SpeechSampleRate)
	spoken, err := e.Synthesize(ctx, SpeechRequest{Input: "Welcome aboard!", Reference: reference, ModelSampling: true, MaxTokens: 80})
	if err != nil {
		t.Fatal(err)
	}
	if len(spoken.Samples) < 4800 || !(slices.Max(spoken.Samples) > .01) || !(slices.Min(spoken.Samples) < -0.01) {
		t.Fatal("invalid reference-conditioned speech")
	}
	got, err := e.Synthesize(ctx, SpeechRequest{Input: "The train to Paris leaves at nine."})
	if err != nil {
		t.Fatal(err)
	}
	x := audio.Resample(got.Samples, got.SampleRate, TranscriptionSampleRate)
	if got.SampleRate != SpeechSampleRate || len(x) != len(wav) {
		t.Fatalf("unexpected output shape: %d samples at %d Hz", len(got.Samples), got.SampleRate)
	}
	var energy, diff float64
	for i, v := range x {
		energy += float64(wav[i] * wav[i])
		diff += float64((wav[i] - v) * (wav[i] - v))
	}
	relative := math.Sqrt(diff / energy)
	t.Logf("%d samples at %d Hz, relative RMS error %.5f", len(got.Samples), got.SampleRate, relative)
	if !got.Watermarked {
		t.Fatal("expected the Perth checkpoint included in task download")
	}
	if !(relative < 0.02) {
		t.Fatal("generated speech differs from the reference")
	}
	// Exercise the cached built-in prefix and the request-wide code
	// budget, even when an input would normally span several passages.
	long := strings.Repeat("The train to Paris leaves at nine. [clear throat] Welcome aboard! ", 8)
	short, err := e.Synthesize(ctx, SpeechRequest{Input: long, MaxTokens: 1})
	if err != nil || len(short.Samples) != 4*960 { // one code plus three trailing silence codes
		t.Fatalf("one-code speech limit: %d samples, %v", len(short.Samples), err)
	}
}

// Run against the downloaded checkpoint selected by task test-model. The
// reference values below come from the floating point Transformers models.
func testJinaModel(t *testing.T, e *Engine) {
	t.Helper()
	const query = "What is the capital of France?"
	ctx := context.Background()
	switch e.Task() {
	case "embed":
		for task, first := range map[string]float64{
			"retrieval": -.0157999, "classification": -.1548001,
			"clustering": .0103673, "text-matching": .0140462,
		} {
			result, err := e.Embed(ctx, EmbedRequest{Inputs: []EmbeddingInput{{Text: query}}, Task: task})
			if err != nil {
				t.Fatal(err)
			}
			checkEmbedding(t, task, result.Embeddings[0], first)
		}
		// Check query and document prompting, multilingual input and
		// normalization after Matryoshka truncation in a search example.
		q, err := e.Embed(ctx, EmbedRequest{
			Inputs: []EmbeddingInput{{Text: query}}, PromptName: "query", Dimensions: 256,
		})
		if err != nil {
			t.Fatal(err)
		}
		documents, err := e.Embed(ctx, EmbedRequest{
			Inputs: []EmbeddingInput{{Text: "Paris is the capital of France."}, {Text: "こんにちは, world!"}}, Dimensions: 256,
		})
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []float64{.8157955, .1293298} {
			doc := documents.Embeddings[i]
			if len(q.Embeddings[0]) != 256 || len(doc) != 256 {
				t.Fatal("expected 256-dimensional embeddings")
			}
			var dot float64
			for j, v := range doc {
				dot += float64(v) * float64(q.Embeddings[0][j])
			}
			if !(math.Abs(dot-want) < .001) {
				t.Errorf("document %d similarity %.6f, want %.6f", i, dot, want)
			}
		}
		tone := make([]float32, 16000)
		for i := range tone {
			tone[i] = float32(math.Sin(2 * math.Pi * float64(i) * 440 / 16000))
		}
		// An odd pre-sampled array longer than the file decoder limit.
		shortClip := make([]image.Image, 33)
		for i := range shortClip {
			shortClip[i] = gradientFrame(96, 96, i)
		}
		inputs := []EmbeddingInput{
			{Image: solidFrame(512, 0)}, {Video: []image.Image{solidFrame(384, 0), solidFrame(384, 255)}, FPS: 2}, {Audio: tone},
			fusedInput(), {Video: shortClip},
		}
		result, err := e.Embed(ctx, EmbedRequest{Inputs: inputs})
		if err != nil {
			t.Fatal(err)
		}
		for i, name := range []string{"image", "video", "audio", "fused", "odd frames"} {
			checkEmbedding(t, name, result.Embeddings[i], []float64{-.0120055, -.0278889, -.014112, -.03937917, -.03823768}[i])
		}
	case "rerank":
		result, err := e.Rerank(ctx, RerankRequest{
			Query: query, Documents: []string{"Berlin is the capital of Germany.", "Paris is the capital of France.", "A bicycle has two wheels."},
			ReturnEmbeddings: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(result.Results) != 3 {
			t.Fatal("expected three results")
		}
		for i, doc := range []int{1, 2, 0} {
			r := result.Results[i]
			t.Logf("document %d score %.6f", r.Index, r.RelevanceScore)
			if r.Index != doc || !(math.Abs(r.RelevanceScore-[]float64{.6273554, -.1169911, -.1206011}[i]) < .001) || len(r.Embedding) != e.encoder.Hidden/2 {
				t.Errorf("unexpected result at rank %d", i)
			}
		}
		if e.limit >= 3949 {
			testRankingBlocks(t, e)
		}
	case "decide":
		// Use raw JSON to retain the training order of the choice keys.
		var req DecisionRequest
		err := json.Unmarshal([]byte(`{
			"state":"Build failed after the API key rotation. Customers cannot publish.",
			"questions":{
				"team":{"type":"choice","instructions":"Which team should take this?","criteria":{"billing":"Charges and refunds","support":"Technical failures","sales":"Questions about buying"}},
				"blocked":{"type":"noul","instructions":"Is the customer blocked right now?"},
				"severity":{"type":"score","instructions":"How severe is the customer impact?","criteria":["none","low","moderate","high","critical"]}
			}
		}`), &req)
		if err != nil {
			t.Fatal(err)
		}
		result, err := e.Decide(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		team, blocked, severity := result.Answers["team"], result.Answers["blocked"].Noul, result.Answers["severity"].Score
		if team.Choice != "support" || !(team.Probabilities["support"] > .9) || blocked == nil || !(*blocked > .99) ||
			severity == nil || !(math.Abs(*severity-3.544096) < .4) || result.InputTokens != 1193 {
			data, _ := json.Marshal(result)
			t.Fatalf("unexpected decisions: %s", data)
		}
		t.Logf("support %.6f, blocked %.6f, severity %.6f", team.Probabilities["support"], *blocked, *severity)
	default:
		t.Fatalf("unexpected task %q", e.Task())
	}
}

// The first 125 documents span multiple attention batches. The second
// result comes from the next block, with a different query embedding.
func testRankingBlocks(t *testing.T, e *Engine) {
	t.Helper()
	docs := make([]string, 130)
	for i := range docs {
		docs[i] = fmt.Sprintf("The school in sector %d of district %d is near a library.", i, i%11)
	}
	docs[1] = "Basel train station is in Switzerland."
	docs[43] = "London is known for the Big Ben clock tower. Waterloo station is about a mile away."
	docs[98] = "Bern railway station is close to the Zytglogge, a historic clock tower in Switzerland."
	docs[128] = "The clock tower below the Swiss railway station of Zürich is famous."
	out, err := e.Rerank(context.Background(), RerankRequest{
		Query:     "Which train station in Switzerland is closest to a famous clock tower?",
		Documents: docs, TopN: 4,
	})
	if err != nil || len(out.Results) != 4 || out.InputTokens != 4256 {
		t.Fatalf("got %d results, %d input tokens: %v", len(out.Results), out.InputTokens, err)
	}
	for i, index := range []int{98, 128, 43, 1} {
		want := []float64{.7555962, .62992686, .3511574, .26494592}[i]
		if got := out.Results[i]; got.Index != index || !(math.Abs(got.RelevanceScore-want) < .001) {
			t.Errorf("rank %d: document %d score %.6f, want %d %.6f", i, got.Index, got.RelevanceScore, index, want)
		}
	}
}

func gradientFrame(w, h, t int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, color.RGBA{uint8(x + 32*t), uint8(2*y + 48*t), uint8((x+y)/2 + 32*t), 255})
		}
	}
	return img
}

// The composite reference exercises image resizing, pre-sampled video
// timestamps, partial audio frames, Unicode normalization and part order.
func fusedInput() EmbeddingInput {
	video := make([]image.Image, 4)
	for i := range video {
		video[i] = gradientFrame(320, 224, i)
	}
	audio := make([]float32, 20113)
	for i := range audio {
		audio[i] = float32(math.Sin(2 * math.Pi * float64(i) * 440 / 16000))
	}
	return EmbeddingInput{Parts: []EmbeddingInput{
		{Text: "cafe\u0301"}, {Image: gradientFrame(327, 246, 1)}, {Video: video}, {Audio: audio}, {Text: "caption"},
	}}
}

func solidFrame(size int, green uint8) image.Image {
	x := image.NewRGBA(image.Rect(0, 0, size, size))
	draw.Draw(x, x.Bounds(), &image.Uniform{C: color.RGBA{255, green, 0, 255}}, image.Point{}, draw.Src)
	return x
}

func checkEmbedding(t *testing.T, name string, v []float32, first float64) {
	t.Helper()
	var ss float64
	for _, x := range v {
		ss += float64(x) * float64(x)
	}
	if len(v) != 1024 || !(math.Abs(ss-1) < 1e-5) || !(math.Abs(float64(v[0])-first) < .001) {
		t.Errorf("%s: got %d dimensions, sum of squares %.6f, first values %v", name, len(v), ss, v[:min(4, len(v))])
	} else {
		t.Logf("%s: %d dimensions, first value %.6f", name, len(v), v[0])
	}
}

func testGemmaModel(t *testing.T, e *Engine) {
	t.Helper()
	req := Request{Prompt: "The capital of France is", MaxTokens: 4}
	want := []int{818, 5279, 529, 7001, 563}
	if !e.cfg.Gemma.Chat {
		// Show the base model the desired completion format.
		req.Prompt = "The capital of Italy is Rome. The capital of France is"
		want = []int{2, 818, 5279, 529, 11702, 563, 13706, 236761, 669, 5279, 529, 7001, 563}
	}
	if ids, err := e.encode(req); err != nil || !slices.Equal(ids, want) {
		t.Fatalf("Gemma raw tokens: %v %v", ids, err)
	}
	if e.cfg.Gemma.Chat {
		req = Request{Messages: []Message{{Role: "user", Text: "What is the capital of France? One word."}}, MaxTokens: 8}
		want = []int{2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236881, 3656, 3658, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101}
		if ids, err := e.encode(req); err != nil || !slices.Equal(ids, want) {
			t.Fatalf("Gemma chat tokens: %v %v", ids, err)
		}
	}
	text, end, err := collect(e, req)
	t.Logf("reply %q, %d input, %d output, finish %s", text, end.InputTokens, end.OutputTokens, end.Finish)
	if err != nil || !strings.HasPrefix(strings.TrimSpace(text), "Paris") || e.cfg.Gemma.Chat && end.Finish != EndTurn {
		t.Fatalf("unexpected completion %q, finish %s: %v", text, end.Finish, err)
	}
}
