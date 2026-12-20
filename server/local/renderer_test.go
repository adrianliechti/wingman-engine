package local

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/png"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman/pkg/provider"
)

func TestRenderer(t *testing.T) {
	r := NewRenderer("turbo", "metal", 4)
	calls := 0
	r.generate = func(ctx context.Context, model string, req engine.ImageRequest) (*image.NRGBA, error) {
		calls++
		if model != "turbo" || req.Backend != "metal" || req.Bits != 4 || req.Width != 1024 || req.Height != 256 || !strings.Contains(req.Prompt, "kite") || !strings.Contains(req.Prompt, "transparent") {
			t.Fatal(model, req)
		}
		return image.NewNRGBA(image.Rect(0, 0, req.Width, req.Height)), nil
	}
	ctx := context.Background()
	out, err := r.Render(ctx, "kite", &provider.RenderOptions{Aspect: provider.AspectRatio4x1, Background: provider.BackgroundTransparent})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(out.Content))
	if err != nil || out.ContentType != "image/png" || cfg.Width != 1024 || cfg.Height != 256 {
		t.Fatal(cfg, err)
	}
	for _, o := range []provider.RenderOptions{
		{Images: []provider.File{{}}}, {Mask: &provider.File{}}, {Format: provider.ImageFormatGIF}, {Resolution: provider.Resolution4K}, {Aspect: "100:1"},
	} {
		if _, err := r.Render(ctx, "kite", &o); err == nil {
			t.Fatal(o)
		}
	}
	r.busy <- struct{}{}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := r.Render(cancelled, "kite", nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatal(calls)
	}
}
