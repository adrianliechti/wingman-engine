package engine

import (
	"context"
	"errors"
	"image"
	"os"
	"path/filepath"
	"testing"
)

func TestImageModelSelection(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WINGMAN_MODELS", root)
	dir := filepath.Join(root, DefaultImageModel)
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model_index.json"), []byte(`{"_class_name":"OtherPipeline"}`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(DefaultImageModel, Options{}); !errors.Is(err, ErrImageModel) {
		t.Fatal(err)
	}
	if _, err := Inspect(DefaultImageModel); err == nil {
		t.Fatal("accepted unknown pipeline")
	}
	if _, err := GenerateImage(context.Background(), "", ImageRequest{Prompt: "cat"}); err == nil || os.IsNotExist(err) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := GenerateImage(ctx, "", ImageRequest{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestImageBits(t *testing.T) {
	for _, req := range []ImageRequest{{Bits: 4}, {Backend: "cpu", Bits: 8}, {Backend: "metal", Bits: 3}} {
		if _, err := GenerateImage(context.Background(), t.TempDir(), req); err == nil || os.IsNotExist(err) {
			t.Fatalf("invalid image precision reached the loader: %v", err)
		}
	}
}

func testImageModel(t *testing.T, dir string) {
	t.Helper()
	report, err := Inspect(dir)
	if err != nil || !report.Supported || !report.ImageGeneration || report.Image {
		t.Fatal(report, err)
	}
	img, err := GenerateImage(context.Background(), dir, ImageRequest{
		Backend: os.Getenv("WINGMAN_TEST_GPU"),
		Prompt:  "A single bright red apple with a green leaf, centered on a white background, studio photograph.",
		Width:   256, Height: 256, Seed: 42,
		Progress: func(i, total int) { t.Logf("step %d/%d", i, total) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if img.Rect != image.Rect(0, 0, 256, 256) {
		t.Fatal(img.Rect)
	}
	var red, white int
	for i := 0; i < len(img.Pix); i += 4 {
		p := img.Pix[i:][:4]
		if p[3] < 128 {
			continue
		}
		if p[0] > 128 && p[1] < 96 && p[2] < 96 {
			red++
		}
		if min(p[0], p[1], p[2]) > 220 {
			white++
		}
	}
	if red < 256 || white < 256 {
		t.Errorf("expected red apple on white, got %d red and %d white pixels", red, white)
	}
}
