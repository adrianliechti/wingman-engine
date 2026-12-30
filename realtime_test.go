package engine

import (
	"context"
	"errors"
	"iter"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func splitAudio(audio []float32, counts ...int) iter.Seq2[[]float32, error] {
	return func(yield func([]float32, error) bool) {
		for i := 0; len(audio) > 0; i++ {
			n := min(len(audio), counts[i%len(counts)])
			if !yield(audio[:n], nil) {
				return
			}
			audio = audio[n:]
		}
	}
}

func testRealtimeModel(t *testing.T, e *Engine, wav []float32) {
	t.Helper()
	ctx := context.Background()
	req := TranscribeRequest{Audio: wav, Timestamps: true}
	result, err := e.Transcribe(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", result)
	const want = "The train to Paris leaves at 9."
	wantSegments := []TranscriptSegment{
		{Start: .24, End: .48, Text: "The"},
		{Start: .48, End: 1.04, Text: "train to"},
		{Start: 1.04, End: 1.44, Text: "Paris"},
		{Start: 1.44, End: 2.08, Text: "leaves at"},
		{Start: 2.08, End: 2.36, Text: "9."},
	}
	if result.Text != want || result.Duration != 2.36 || !slices.Equal(result.Segments, wantSegments) {
		t.Fatalf("unexpected transcript %+v", result)
	}
	start := time.Now()
	var text strings.Builder
	// Split within a mel frame and cross multiple encoder and decoder
	// boundaries. The same model instance must also reset its KV state.
	for delta, err := range e.TranscribeStream(ctx, TranscribeRequest{DelayMS: 480}, splitAudio(wav, 173, 13301, 27, 11277)) {
		if err != nil {
			t.Fatal(err)
		}
		if text.Len() == 0 {
			t.Logf("first text after %v", time.Since(start))
		}
		text.WriteString(delta)
	}
	t.Logf("streamed 2.36 seconds in %v", time.Since(start))
	if text.String() != want {
		t.Fatalf("streamed %q, want %q", text.String(), want)
	}
	for _, req := range []TranscribeRequest{{Audio: wav, DelayMS: 110}, {Audio: wav, Prompt: "station"}, {Audio: wav, Language: "en"}} {
		if _, err := e.Transcribe(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Fatalf("accepted unsupported request: %v", err)
		}
	}
}

func TestRealtime(t *testing.T) {
	checkRealtime(t, "cpu")
}

func TestGPURealtime(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkRealtime(t, backend)
}

func checkRealtime(t *testing.T, backend string) {
	dir := t.TempDir()
	if err := testmodel.Realtime(dir); err != nil {
		t.Fatal(err)
	}
	report, err := Inspect(dir)
	if err != nil || !report.Supported || !report.Transcription || !report.StreamingTranscription || report.SampleRate != 16000 || report.Architecture != "voxtral_realtime" {
		t.Fatal(report, err)
	}
	e, err := Open(dir, Options{Backend: backend})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ctx := context.Background()
	wav := make([]float32, 1280*96+13)
	for i := range wav {
		wav[i] = float32(math.Sin(float64(i) / 20))
	}
	want := strings.Repeat("a", 107)
	for _, ms := range []int{0, 80, 2400, 480} {
		var text strings.Builder
		for s, err := range e.TranscribeStream(ctx, TranscribeRequest{DelayMS: ms}, splitAudio(wav, 8521, 83, 24179, 50499)) {
			if err != nil {
				t.Fatal(err)
			}
			text.WriteString(s)
		}
		if text.String() != want {
			t.Fatalf("%d ms: %q", ms, text.String())
		}
	}
	broken := errors.New("broken stream")
	fail := func(yield func([]float32, error) bool) { yield(nil, broken) }
	for _, err := range e.TranscribeStream(ctx, TranscribeRequest{}, fail) {
		if !errors.Is(err, broken) {
			t.Fatal(err)
		}
	}
	for s, err := range e.TranscribeStream(ctx, TranscribeRequest{Audio: wav}, nil) {
		if s != "a" || err != nil {
			t.Fatal(s, err)
		}
		break
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	for s, err := range e.TranscribeStream(cancelCtx, TranscribeRequest{Audio: wav}, nil) {
		if err == nil {
			cancel()
			continue
		}
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancellation %q %v", s, err)
		}
	}
	for _, req := range []TranscribeRequest{{}, {Audio: []float32{float32(math.NaN())}}, {Audio: wav, DelayMS: 1600}, {Audio: wav, DelayMS: -80}, {Audio: wav, Language: "fr"}, {Audio: wav, Prompt: "hello"}} {
		if _, err := e.Transcribe(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(err)
		}
	}
	result, err := e.Transcribe(ctx, TranscribeRequest{Audio: wav, Language: "auto", Timestamps: true})
	if err != nil || result.Text != want || len(result.Segments) != 1 || result.Segments[0].Text != want || result.Segments[0].End != result.Duration {
		t.Fatal(result, err)
	}
	e.Close()
	if _, err := e.Transcribe(ctx, TranscribeRequest{Audio: wav}); !errors.Is(err, errClosed) {
		t.Fatal(err)
	}
}
