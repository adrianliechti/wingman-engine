package engine

import (
	"context"
	"fmt"
	"image"

	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
)

// DefaultImageModel is the local snapshot used by GenerateImage.
const DefaultImageModel = "Qwen-Image-2.1-Turbo"

// ImageRequest describes one text-to-image generation. Width and Height are
// in pixels, in multiples of 32. A zero dimension defaults to 512. Zero Steps
// selects the checkpoint's schedule. Seed controls the initial noise, including zero.
type ImageRequest struct {
	Backend       string // cpu (default), metal or cuda
	Bits          int    // GPU diffusion weights: 0 (source), 4 or 8
	Prompt        string
	Width, Height int
	Steps         int
	Seed          uint64
	// Progress runs synchronously after each completed denoising step.
	Progress func(completed, total int)
}

// GenerateImage resolves a snapshot name or path like Open and runs the
// Qwen-Image-2.1 pipeline on the selected backend. The result has unpremultiplied alpha.
func GenerateImage(ctx context.Context, model string, req ImageRequest) (*image.NRGBA, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if model == "" {
		model = DefaultImageModel
	}
	switch req.Backend {
	case "", "cpu", "metal", "cuda":
	default:
		return nil, fmt.Errorf("unknown image backend %q", req.Backend)
	}
	if req.Bits != 0 && req.Bits != 4 && req.Bits != 8 {
		return nil, fmt.Errorf("image weight bits must be 0, 4 or 8")
	}
	if req.Bits != 0 && (req.Backend == "" || req.Backend == "cpu") {
		return nil, fmt.Errorf("quantized image weights require metal or cuda")
	}
	dir, err := ModelPath(model)
	if err != nil {
		return nil, err
	}
	m, err := qwenimage.Open(dir)
	if err != nil {
		return nil, err
	}
	if req.Backend != "" && req.Backend != "cpu" {
		m.Device, err = gpu.NewImageDevice(ctx, req.Backend, req.Bits)
		if err != nil {
			return nil, err
		}
		defer m.Device.Close()
	}
	if req.Width == 0 {
		req.Width = 512
	}
	if req.Height == 0 {
		req.Height = 512
	}
	return m.Generate(ctx, req.Prompt, req.Width, req.Height, req.Steps, req.Seed, req.Progress)
}
