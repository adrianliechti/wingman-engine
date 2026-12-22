package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"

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
	frames, err := decodeVideo(ctx, path, pixels, "fps=2:round=up,scale='min(iw,672)':'min(ih,672)':force_original_aspect_ratio=decrease", 600)
	return engine.Part{Video: frames, FPS: 2}, err
}

// Decode containers only at the CLI boundary. Preserve the selected frames
// even when they have uneven timestamps.
func decodeVideo(ctx context.Context, path string, pixels *int, filter string, limit int) ([]image.Image, error) {
	return decodePNGs(ctx, pixels, limit, "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", path,
		"-map", "0:v:0", "-an", "-vf", filter, "-fps_mode", "passthrough",
		"-frames:v", strconv.Itoa(limit+1), "-c:v", "png", "-f", "image2pipe", "pipe:1")
}

// Stream video frames or document pages without writing intermediate files.
func decodePNGs(ctx context.Context, pixels *int, limit int, tool string, args ...string) ([]image.Image, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, tool, args...)
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	cmd.Stderr = os.Stderr
	if err = cmd.Start(); err != nil {
		return nil, fmt.Errorf("start %s: %w", tool, err)
	}
	frames, err := readPNGs(bufio.NewReader(pipe), pixels, limit)
	if err != nil {
		cancel()
	}
	if wait := cmd.Wait(); err == nil {
		err = wait
	}
	if err != nil {
		return nil, fmt.Errorf("decode with %s: %w", tool, err)
	}
	return frames, nil
}

func readPNGs(reader *bufio.Reader, pixels *int, limit int) ([]image.Image, error) {
	var frames []image.Image
	for {
		if _, err := reader.Peek(1); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return nil, err
		}
		// Check the pixel budget before allocating the entire frame.
		var header bytes.Buffer
		cfg, err := png.DecodeConfig(io.TeeReader(reader, &header))
		if err != nil {
			return nil, err
		}
		if len(frames) >= limit || cfg.Height > 32768 || cfg.Width > 32768 || cfg.Width*cfg.Height > *pixels {
			return nil, errors.New("media exceeds frame or pixel budget")
		}
		*pixels -= cfg.Width * cfg.Height
		img, err := png.Decode(io.MultiReader(&header, reader))
		if err != nil {
			return nil, err
		}
		frames = append(frames, img)
	}
	if len(frames) == 0 {
		return nil, errors.New("no images")
	}
	return frames, nil
}
