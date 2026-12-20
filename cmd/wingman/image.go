package main

import (
	"context"
	"flag"
	"fmt"
	"image/png"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
)

func generateImage(args []string) error {
	f := flag.NewFlagSet("image", flag.ContinueOnError)
	dir := f.String("model", engine.DefaultImageModel, "Qwen-Image-2.1 snapshot name or directory")
	output := f.String("output", "image.png", "destination PNG file")
	var req engine.ImageRequest
	f.StringVar(&req.Backend, "backend", "cpu", "cpu, metal or cuda")
	f.IntVar(&req.Bits, "bits", 0, "GPU diffusion weight bits (0 for source, 4 or 8)")
	f.StringVar(&req.Prompt, "prompt", "", "image description")
	f.IntVar(&req.Width, "width", 512, "image width in pixels (multiple of 32)")
	f.IntVar(&req.Height, "height", 512, "image height in pixels (multiple of 32)")
	f.IntVar(&req.Steps, "steps", 0, "denoising steps (default 8 for Turbo, 40 for base)")
	f.Uint64Var(&req.Seed, "seed", 0, "sampling seed")
	if err := f.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if strings.TrimSpace(req.Prompt) == "" || f.NArg() != 0 {
		return fmt.Errorf("expected -prompt TEXT [-output FILE.png]")
	}
	if req.Width <= 0 || req.Height <= 0 {
		return fmt.Errorf("image dimensions must be positive")
	}
	if !strings.EqualFold(filepath.Ext(*output), ".png") {
		return fmt.Errorf("image output must be a .png file")
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	// Keep partial files out of the destination and check writability up front.
	file, err := os.CreateTemp(filepath.Dir(*output), ".wingman-*.png")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	defer file.Close()
	start := time.Now()
	req.Progress = func(done, total int) {
		fmt.Fprintf(os.Stderr, "step %d/%d · %v elapsed\n", done, total, time.Since(start).Round(time.Millisecond))
	}
	img, err := engine.GenerateImage(ctx, *dir, req)
	if err != nil {
		return err
	}
	if err := png.Encode(file, img); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if err := os.Rename(file.Name(), *output); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s · %d × %d · %v total\n", *output, img.Rect.Dx(), img.Rect.Dy(), time.Since(start).Round(time.Millisecond))
	return nil
}
