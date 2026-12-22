package engine

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func visionFixture(t *testing.T) (*Engine, string) {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Vision(dir); err != nil {
		t.Fatal(err)
	}
	report, err := Inspect(dir)
	if err != nil || !report.Supported || !report.Image || !report.Video {
		t.Fatal(report, err)
	}
	e, err := Open(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	return e, dir
}

func solid(c color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(1, 3, 33, 35))
	draw.Draw(img, img.Bounds(), image.NewUniform(c), image.Point{}, draw.Src)
	return img
}

func visionRequest(parts ...Part) Request {
	return Request{Messages: []Message{{Role: "user", Parts: parts}}, MaxTokens: 1}
}

func TestVisionPrompt(t *testing.T) {
	e, _ := visionFixture(t)
	e.sessions.budget = 32 << 20
	red := solid(color.RGBA{255, 0, 0, 255})
	blue := solid(color.RGBA{0, 0, 255, 255})
	r := visionRequest(Part{Text: "<|image_pad|>"}, Part{Image: red}, Part{Text: "then"}, Part{Video: []image.Image{blue, red, blue}}, Part{Text: "?"})
	var m mediaPrompt
	ids, err := e.encodePrompt(r, &m)
	if err != nil || len(m.spans) != 3 {
		t.Fatal(m, err)
	}
	s := m.spans[0]
	if s.Width != 8 || s.Height != 8 || m.spans[2].B != blue {
		t.Fatal(m)
	}
	var pads int
	for _, id := range ids {
		if id == 270 {
			pads++
		}
	}
	if pads != 64 || ids[s.start-1] != 268 || ids[s.start+64] != 269 || ids[m.spans[1].start] != 271 {
		t.Fatal(ids)
	}
	pos := m.positions(e.limit)
	p := uint32(s.start)
	if pos[s.start+10] != [3]uint32{p, p + 1, p + 2} || pos[s.start+64] != [3]uint32{p + 8, p + 8, p + 8} {
		t.Fatal(pos[s.start : s.start+65])
	}
	_, first, err := collect(e, r)
	if err != nil || first.InputTokens != len(ids) || first.CachedTokens != 0 {
		t.Fatal(first, err)
	}
	logits := slices.Clone(e.promptLogits)
	other := Request{Prompt: "another session", MaxTokens: 1, Cache: CacheControl{Key: "other"}}
	if _, _, err := collect(e, other); err != nil {
		t.Fatal(err)
	}
	_, again, err := collect(e, r)
	if err != nil || again.CachedTokens != first.InputTokens {
		t.Fatal(again, err)
	}
	if _, _, err := collect(e, other); err != nil {
		t.Fatal(err)
	}
	draw.Draw(red, red.Bounds(), blue, blue.Bounds().Min, draw.Src)
	_, changed, err := collect(e, r)
	if err != nil || changed.CachedTokens != 0 || slices.Equal(e.promptLogits, logits) {
		t.Fatalf("stale image prefix: %+v %v", changed, err)
	}
	r.Cache = CacheControl{Key: "parts", Explicit: true, ThroughMessage: 1, ThroughPart: 2}
	_, a, err := collect(e, r)
	if err != nil || a.CacheWriteTokens != s.start+65 {
		t.Fatal(a, err)
	}
	_, b, err := collect(e, r)
	if err != nil || b.CachedTokens != a.CacheWriteTokens {
		t.Fatal(b, err)
	}
}

func TestVisionValidation(t *testing.T) {
	e, _ := visionFixture(t)
	img := solid(color.RGBA{255, 0, 0, 255})
	for _, r := range []Request{
		visionRequest(Part{}),
		visionRequest(Part{Text: "both", Image: img}),
		visionRequest(Part{Video: []image.Image{}}),
		visionRequest(Part{Video: []image.Image{img, nil}}),
		visionRequest(Part{Video: []image.Image{img}, FPS: math.NaN()}),
		visionRequest(Part{Image: image.NewGray(image.Rect(0, 0, 256, 256))}),
		{Messages: []Message{{Role: "assistant", Parts: []Part{{Image: img}}}}},
		{Messages: []Message{{Role: "user", Text: "a", Parts: []Part{{Image: img}}}}},
	} {
		if _, _, err := collect(e, r); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(r, err)
		}
	}
	if _, _, err := collect(fixture(t, Options{}), visionRequest(Part{Image: img})); !errors.Is(err, ErrInvalidRequest) {
		t.Fatal(err)
	}
}

func TestGPUVision(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkVisionDevice(t, backend)
}

func checkVisionDevice(t *testing.T, backend string) {
	t.Helper()
	t.Setenv("WINGMAN_METAL_BATCH", "7")
	e, dir := visionFixture(t)
	checkVisualPrompts(t, backend, e, dir)
}

func checkVisualPrompts(t *testing.T, backend string, e *Engine, dir string) {
	t.Helper()
	s, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	p, err := planModel(e.cfg, s, e.limit)
	if err != nil {
		t.Fatal(err)
	}
	device, err := newGPU(p, Options{Backend: backend, Context: e.limit})
	if err != nil {
		t.Fatal(err)
	}
	defer device.Close()
	red, blue := solid(color.RGBA{255, 0, 0, 255}), solid(color.RGBA{0, 0, 255, 255})
	still := visionRequest(Part{Image: red}, Part{Text: "what?"})
	video := visionRequest(Part{Video: []image.Image{red, blue, blue}}, Part{Text: "what?"})
	run := func(r Request) []float32 {
		e.resetPrefix()
		if _, _, err := collect(e, r); err != nil {
			t.Fatal(err)
		}
		return slices.Clone(e.promptLogits)
	}
	text := Request{Prompt: "text", MaxTokens: 1}
	stillLogits, videoLogits, plain := run(still), run(video), run(text)
	ref := e.run
	defer func() { e.run = ref }()
	e.run = device
	for _, pair := range []struct {
		req  Request
		want []float32
	}{{still, stillLogits}, {video, videoLogits}, {text, plain}} {
		got := run(pair.req)
		for j, y := range pair.want {
			if !(math.Abs(float64(got[j]-y)) < 1e-3) {
				t.Fatalf("logit %d got %g want %g", j, got[j], y)
			}
		}
	}
}

func TestVisionCancel(t *testing.T) {
	e, _ := visionFixture(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	img := solid(color.RGBA{255, 0, 0, 255})
	r := visionRequest(Part{Image: img})
	var m mediaPrompt
	if _, err := e.encodePrompt(r, &m); err != nil {
		t.Fatal(err)
	}
	if _, err := e.bindMedia(ctx, m, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
