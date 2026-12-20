package local

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"math"
	"math/rand/v2"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman/pkg/provider"
)

// Renderer serializes image requests so concurrent clients share the same
// memory budget. A disconnected client can cancel while waiting for its turn.
type Renderer struct {
	model, backend string
	bits           int
	busy           chan struct{}
	generate       func(context.Context, string, engine.ImageRequest) (*image.NRGBA, error)
}

func NewRenderer(model, backend string, bits int) *Renderer {
	return &Renderer{model: model, backend: backend, bits: bits, busy: make(chan struct{}, 1), generate: engine.GenerateImage}
}

func (r *Renderer) Render(ctx context.Context, prompt string, o *provider.RenderOptions) (*provider.Rendering, error) {
	if o == nil {
		o = &provider.RenderOptions{}
	}
	if strings.TrimSpace(prompt) == "" {
		return nil, errors.New("image prompt is required")
	}
	if len(o.Images) > 0 || o.Mask != nil || o.Markup != nil {
		return nil, errors.New("image editing is unsupported")
	}
	if o.Format != "" && o.Format != provider.ImageFormatPNG || o.Duration != nil || o.FrameCount != nil || o.FrameDuration != nil {
		return nil, errors.New("only still PNG output is supported")
	}
	// Wingman supplies a normalized aspect ratio and an independent resolution.
	side := 512
	switch o.Resolution {
	case "", provider.Resolution512:
	case provider.Resolution1K:
		side = 1024
	case provider.Resolution2K:
		side = 2048
	default:
		return nil, errors.New("supported resolutions are 0.5K, 1K and 2K")
	}
	ratio := 1.0
	if o.Aspect != "" {
		var a, b int
		if _, err := fmt.Sscanf(string(o.Aspect), "%d:%d", &a, &b); err != nil || a <= 0 || b <= 0 {
			return nil, errors.New("invalid aspect ratio")
		}
		ratio = math.Sqrt(float64(a) / float64(b))
	}
	width := int(math.Round(float64(side)*ratio/32)) * 32
	height := int(math.Round(float64(side)/ratio/32)) * 32
	if width < 32 || height < 32 || width > 4096 || height > 4096 {
		return nil, errors.New("unsupported image dimensions")
	}
	if o.Background == provider.BackgroundTransparent {
		prompt = "Create an RGBA image with transparency. " + prompt + " Use a transparent background with an alpha channel."
	}
	select {
	case r.busy <- struct{}{}:
		defer func() { <-r.busy }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	img, err := r.generate(ctx, r.model, engine.ImageRequest{Backend: r.backend, Bits: r.bits, Prompt: prompt, Width: width, Height: height, Seed: rand.Uint64()})
	if err != nil {
		return nil, err
	}
	if o.Background == provider.BackgroundOpaque {
		// Composite straight alpha over white.
		for i := 0; i < len(img.Pix); i += 4 {
			p := img.Pix[i:][:4]
			for j := 0; j < 3; j++ {
				p[j] = 255 - uint8(((255-int(p[j]))*int(p[3])+127)/255)
			}
			p[3] = 255
		}
	}
	var data bytes.Buffer
	if err := png.Encode(&data, img); err != nil {
		return nil, err
	}
	return &provider.Rendering{Content: data.Bytes(), ContentType: "image/png"}, nil
}
