package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/media"
)

type attachment struct {
	path  string
	video bool
}

func (a attachment) read(ctx context.Context, pixels *int) (engine.Part, error) {
	path, err := filepath.Abs(a.path)
	if err != nil {
		return engine.Part{}, err
	}
	f, err := os.Open(path)
	if err != nil {
		return engine.Part{}, err
	}
	defer f.Close()
	if !a.video {
		img, err := media.Decode(f, pixels)
		return engine.Part{Image: img}, err
	}
	// Decode containers only at the CLI boundary. Keep the engine usable
	// with caller-supplied frames and no external runtime dependencies.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", path,
		"-an", "-vf", "fps=2:round=up,scale='min(iw,672)':'min(ih,672)':force_original_aspect_ratio=decrease",
		"-frames:v", "601", "-c:v", "png", "-f", "image2pipe", "pipe:1")
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return engine.Part{}, err
	}
	cmd.Stderr = os.Stderr
	if err = cmd.Start(); err != nil {
		return engine.Part{}, fmt.Errorf("video input requires ffmpeg: %w", err)
	}
	reader := bufio.NewReader(pipe)
	var frames []image.Image
	for {
		if _, err = reader.Peek(1); errors.Is(err, io.EOF) {
			err = nil
			break
		}
		if err != nil {
			break
		}
		var img image.Image
		img, err = png.Decode(reader)
		if err != nil {
			break
		}
		*pixels -= img.Bounds().Dx() * img.Bounds().Dy()
		if len(frames) >= 600 || *pixels < 0 {
			err = errors.New("video exceeds frame or pixel budget")
			break
		}
		frames = append(frames, img)
	}
	if err != nil {
		cancel()
	}
	if wait := cmd.Wait(); err == nil {
		err = wait
	}
	if err != nil {
		return engine.Part{}, fmt.Errorf("decode video: %w", err)
	}
	if len(frames) == 0 {
		return engine.Part{}, errors.New("video yielded no frames at 2 fps")
	}
	return engine.Part{Video: frames, FPS: 2}, nil
}
