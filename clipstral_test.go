package engine

import (
	"context"
	"errors"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/clipstral"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

func clipstralFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Clipstral(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func clipstralInputs() []EmbeddingInput {
	return []EmbeddingInput{
		{Text: "hello"}, {Text: "über 42"},
		{Image: gradientFrame(41, 38, 0)}, {Image: gradientFrame(50, 20, 1)},
		{Image: gradientFrame(27, 64, 2)}, {Image: gradientFrame(41, 41, 3)},
		{Video: []image.Image{gradientFrame(64, 45, 0), gradientFrame(64, 45, 1)}}, {Text: "hello</s>ignored"}, {},
	}
}

func TestClipstral(t *testing.T) {
	dir := clipstralFixture(t)
	r, err := Inspect(dir)
	if err != nil || !r.Supported || r.Architecture != "mistral_contrastive" || !r.Embeddings || !r.Image || !r.Video || r.Audio || r.Dimensions != 64 || len(r.Tasks) != 0 {
		t.Fatal(r, err)
	}
	if _, err := Open(dir, Options{Bits: 4}); !errors.Is(err, ErrSourceWeights) {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{Context: 1}); err == nil {
		t.Fatal("accepted context without room for BOS and EOS")
	}
	e, err := Open(dir, Options{Context: 8})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.Task() != "embed" {
		t.Fatal(e.Task())
	}
	ctx := context.Background()
	inputs := clipstralInputs()
	out, err := e.Embed(ctx, EmbedRequest{Inputs: inputs, Dimensions: 64})
	if err != nil || len(out.Embeddings) != len(inputs) || out.InputTokens != 3+8+4+2+2+4+2+3+2 {
		t.Fatal(out.InputTokens, len(out.Embeddings), err)
	}
	for i, in := range inputs {
		one, err := e.Embed(ctx, EmbedRequest{Inputs: []EmbeddingInput{in}})
		if err != nil {
			t.Fatal(err)
		}
		v := out.Embeddings[i]
		compareJina(t, one.Embeddings[0], v)
		var ss float64
		for _, x := range v {
			ss += float64(x * x)
		}
		if len(v) != 64 || !(math.Abs(ss-1) < 1e-5) {
			t.Fatalf("embedding %d length %d norm %f", i, len(v), ss)
		}
	}
	compareJina(t, out.Embeddings[0], out.Embeddings[len(inputs)-2])
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := e.Embed(canceled, EmbedRequest{Inputs: inputs}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	img := inputs[2].Image
	for _, r := range []EmbedRequest{
		{}, {Inputs: inputs, Task: "retrieval"}, {Inputs: inputs, PromptName: "query"}, {Inputs: inputs, Dimensions: 32},
		{Inputs: []EmbeddingInput{{Text: "two", Image: img}}}, {Inputs: []EmbeddingInput{{Parts: inputs}}},
		{Inputs: []EmbeddingInput{{Audio: []float32{0}}}}, {Inputs: []EmbeddingInput{{Video: []image.Image{}}}},
		{Inputs: []EmbeddingInput{{Video: []image.Image{img, nil}}}}, {Inputs: []EmbeddingInput{{Video: []image.Image{img, gradientFrame(40, 40, 0)}}}},
		{Inputs: []EmbeddingInput{{Text: "\xff"}}},
	} {
		if _, err := e.Embed(ctx, r); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(err)
		}
	}
	if err := os.Remove(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	if r, err := Inspect(dir); err != nil || r.Supported || r.Reason == "" {
		t.Fatal(r, err)
	}
}

func TestClipstralPhotoLimit(t *testing.T) {
	e, err := Open(clipstralFixture(t), Options{Context: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	// Each square still uses four tokens. The context applies per photo,
	// including when another photo has to start a fresh vision batch.
	first := EmbeddingInput{Image: gradientFrame(45, 45, 1)}
	last := EmbeddingInput{Image: gradientFrame(31, 40, 2)}
	inputs := slices.Repeat([]EmbeddingInput{first}, vision.EmbeddingBatchTokens/4)
	inputs = append(inputs, last, first)
	ctx := context.Background()
	out, err := e.Embed(ctx, EmbedRequest{Inputs: inputs})
	if err != nil || len(out.Embeddings) != len(inputs) || out.InputTokens != 4*len(inputs) {
		t.Fatal(len(out.Embeddings), out.InputTokens, err)
	}
	compareJina(t, out.Embeddings[0], out.Embeddings[len(inputs)-1])
	if slices.Equal(out.Embeddings[0], out.Embeddings[len(inputs)-2]) {
		t.Fatal("lost distinct photo across batch boundary")
	}
	bad := EmbeddingInput{Image: image.NewRGBA(image.Rectangle{})}
	_, err = e.Embed(ctx, EmbedRequest{Inputs: []EmbeddingInput{first, last, bad}})
	if !errors.Is(err, ErrInvalidRequest) || !strings.Contains(err.Error(), "input 2:") {
		t.Fatal(err)
	}
}

type photoDevice interface {
	clipstral.Device
	vision.Device
	vision.LayerDevice
}

type recordPhotoBatches struct {
	photoDevice
	spans [][2]int
}

func (d *recordPhotoBatches) EncodeLayers(x []float32, tower vision.Tower) (bool, error) {
	if len(tower.Frames) > len(d.spans) {
		d.spans = tower.Frames
	}
	return d.photoDevice.EncodeLayers(x, tower)
}

func TestGPUClipstral(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkClipstralDevice(t, backend)
}

// BenchmarkClipstralPhotos measures a warm engine on decoded 12 MP photos.
// It includes conversion and resizing, but excludes file I/O and JPEG decode.
func BenchmarkClipstralPhotos(b *testing.B) {
	dir := os.Getenv("WINGMAN_TEST_MODEL")
	if dir == "" {
		b.Skip("set WINGMAN_TEST_MODEL to Mistral-Multimodal-Embed-1B")
	}
	e, err := Open(dir, Options{Backend: os.Getenv("WINGMAN_TEST_GPU")})
	if err != nil {
		b.Fatal(err)
	}
	defer e.Close()
	photos := make([]EmbeddingInput, 4)
	for i := range photos {
		im := image.NewYCbCr(image.Rect(0, 0, 4032, 3024), image.YCbCrSubsampleRatio420)
		for j := range im.Y {
			im.Y[j] = byte(j*3 + i)
		}
		for j := range im.Cb {
			im.Cb[j], im.Cr[j] = byte(j*11+i), byte(j*17+i*9)
		}
		photos[i].Image = im
	}
	for _, tc := range []struct {
		name string
		size int
	}{{"single", 1}, {"batch", len(photos)}} {
		b.Run(tc.name, func(b *testing.B) {
			run := func() {
				for inputs := range slices.Chunk(photos, tc.size) {
					if _, err := e.Embed(context.Background(), EmbedRequest{Inputs: inputs}); err != nil {
						b.Fatal(err)
					}
				}
			}
			run()
			b.ResetTimer()
			for range b.N {
				run()
			}
			b.ReportMetric(float64(b.N*len(photos))/b.Elapsed().Seconds(), "photos/s")
		})
	}
}

func checkClipstralDevice(t *testing.T, backend string) {
	dir := clipstralFixture(t)
	get := func(backend string) [][]float32 {
		e, err := Open(dir, Options{Backend: backend})
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		var recorder *recordPhotoBatches
		if backend != "cpu" {
			m := e.embedder.(*clipstral.Model)
			recorder = &recordPhotoBatches{photoDevice: m.Device.(photoDevice)}
			m.Device = recorder
		}
		out, err := e.Embed(context.Background(), EmbedRequest{Inputs: clipstralInputs()})
		if err != nil {
			t.Fatal(err)
		}
		if recorder != nil && !slices.Equal(recorder.spans, [][2]int{{0, 16}, {16, 24}, {24, 32}, {32, 48}}) {
			t.Fatalf("wanted four independent photos in a single device call, got %v", recorder.spans)
		}
		return out.Embeddings
	}
	want, got := get("cpu"), get(backend)
	for i, v := range want {
		compareJina(t, v, got[i])
	}
}

// Reference values from the pinned checkpoint's FP32 Transformers model.
func testClipstralModel(t *testing.T, e *Engine) {
	video := make([]image.Image, 16)
	for i := range video {
		video[i] = gradientFrame(320, 224, i)
	}
	inputs := []EmbeddingInput{
		{Text: "What is the capital of France?"}, {Text: "Äpfel42! 中文, cafe\u0301 🇨🇭\n"}, {Text: "A</s>B"},
		{Image: gradientFrame(327, 246, 1)}, {Image: gradientFrame(937, 688, 0)}, {Video: video},
	}
	want := [][4]float64{
		{-.03954882, .032157507, .003972499, -.01787866},
		{.00263608, .015822295, .016716188, .022747356},
		{-.0096194, -.009302034, .021571035, -.005497655},
		{-.00776341, -.016828895, -.019639505, -.0013427193},
		{-.00469165, -.034140036, -.013047896, -.0044910233},
		{-.01655475, -.03741832, .04262579, .023918966},
	}
	result, err := e.Embed(context.Background(), EmbedRequest{Inputs: inputs})
	if err != nil || len(result.Embeddings) != len(want) || result.InputTokens != 9+22+3+208+192+768 {
		t.Fatal(result.InputTokens, len(result.Embeddings), err)
	}
	for i, vec := range result.Embeddings {
		checkEmbedding(t, "Clipstral", vec, want[i][0])
		for j, k := range []int{0, 100, 322, 1023} {
			if !(math.Abs(float64(vec[k])-want[i][j]) < .0001) {
				t.Errorf("vector %d[%d] got %g want %g", i, k, vec[k], want[i][j])
			}
		}
	}
}
