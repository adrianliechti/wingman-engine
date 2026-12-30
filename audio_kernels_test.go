package engine

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func speechFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.VoxtralTTS(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestVoxtralSpeech(t *testing.T) {
	dir := speechFixture(t)
	report, err := Inspect(dir)
	if err != nil || !report.SpeechGeneration || report.SampleRate != 24000 || !slices.Equal(report.Voices, []string{"casual_male", "neutral_female"}) {
		t.Fatal(report, err)
	}
	e, err := Open(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ctx := context.Background()
	req := SpeechRequest{Input: "All aboard!", MaxTokens: 13}
	var all []float32
	var sizes []int
	for result, err := range e.SynthesizeStream(ctx, req) {
		if err != nil {
			t.Fatal(err)
		}
		sizes = append(sizes, len(result.Samples))
		all = append(all, result.Samples...)
	}
	if !slices.Equal(sizes, []int{5 * 1920, 5 * 1920, 3 * 1920}) {
		t.Fatal(sizes)
	}
	for range e.SynthesizeStream(ctx, req) {
		break
	}
	again, err := e.Synthesize(ctx, req)
	if err != nil || !slices.Equal(again.Samples, all) || again.SampleRate != 24000 || len(again.WAV()) != 44+len(all)*2 {
		t.Fatal("unexpected synthesis after stopping a stream", err)
	}
	for _, change := range []SpeechRequest{
		{Input: req.Input, Voice: "neutral_female", MaxTokens: req.MaxTokens},
		{Input: req.Input, Seed: 4, MaxTokens: req.MaxTokens},
		{Input: req.Input, Guidance: 1, MaxTokens: req.MaxTokens},
	} {
		out, err := e.Synthesize(ctx, change)
		if err != nil || slices.Equal(all, out.Samples) {
			t.Fatal("expected different waveform", err)
		}
	}
	for _, req := range []SpeechRequest{
		{}, {Input: " "}, {Input: "\xff"}, {Input: "hello", Voice: "../casual_male"}, {Input: "hello", Voice: "missing"},
		{Input: "hello", MaxTokens: 2049}, {Input: "hello", MaxTokens: -1}, {Input: "hello", Guidance: math.NaN()}, {Input: strings.Repeat("a", 5000)},
	} {
		if _, err := e.Synthesize(ctx, req); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "voice_embedding", "casual_male.pt"), []byte("invalid zip"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Synthesize(ctx, req); err == nil {
		t.Fatal("accepted invalid voice archive")
	}
	if r, err := Inspect(dir); err != nil || r.Supported || r.Reason == "" {
		t.Fatal(r, err)
	}
}

func TestGPUVoxtralSpeech(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkSpeechDevice(t, backend)
}

func checkSpeechDevice(t *testing.T, backend string) {
	dir := speechFixture(t)
	get := func(backend string) []float32 {
		e, err := Open(dir, Options{Backend: backend})
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		result, err := e.Synthesize(context.Background(), SpeechRequest{Input: "Hello", MaxTokens: 7, Seed: 23})
		if err != nil || len(result.Samples) != 7*1920 {
			t.Fatal(len(result.Samples), err)
		}
		return result.Samples
	}
	want, got := get("cpu"), get(backend)
	var energy, diff float64
	for i, x := range want {
		energy += float64(x * x)
		diff += float64((got[i] - x) * (got[i] - x))
	}
	if !(math.Sqrt(diff/energy) < .001) {
		t.Fatalf("waveform relative error %f", math.Sqrt(diff/energy))
	}
}

// Reference samples from a separate FP32 PyTorch run with the same
// Gaussian noise, seven Euler steps and a guidance scale of 1.2.
func testVoxtralSpeech(t *testing.T, e *Engine) {
	t.Helper()
	ctx := context.Background()
	req := SpeechRequest{Input: "The train to Paris leaves at nine."}
	report, err := Inspect(os.Getenv("WINGMAN_TEST_MODEL"))
	if err != nil || len(report.Voices) != 20 {
		t.Fatal(report.Voices, err)
	}
	out, err := e.Synthesize(ctx, req)
	if err != nil || out.SampleRate != 24000 || len(out.Samples) != 53760 {
		t.Fatalf("%d samples at %d Hz: %v", len(out.Samples), out.SampleRate, err)
	}
	var ss float64
	for _, x := range out.Samples {
		ss += float64(x * x)
	}
	rms := math.Sqrt(ss / float64(len(out.Samples)))
	t.Logf("%d samples, RMS %.6f", len(out.Samples), rms)
	if !(math.Abs(rms-.09977973) < .0001) {
		t.Errorf("unexpected RMS %f", rms)
	}
	for i, want := range map[int]float64{
		1833: -.0932717, 4801: .0053027, 6342: -.1887174, 9599: -.0283742, 9600: -.0268376, 13052: -.0671925,
		19200: .0883424, 21206: .0193057, 23324: -.029113, 28460: -.0641631, 30777: .0440073, 35614: .0118946,
		39658: .0818787, 41240: .2087117, 45990: .1627768, 49234: -.2997942, 51677: -.0088907,
	} {
		if !(math.Abs(float64(out.Samples[i])-want) < .0003) {
			t.Errorf("sample %d got %g want %g", i, out.Samples[i], want)
		}
	}
	out, err = e.Synthesize(ctx, SpeechRequest{Input: "Guten Tag!", Voice: "de_female", MaxTokens: 1})
	if err != nil || len(out.Samples) != 1920 {
		t.Fatal(len(out.Samples), err)
	}
}
