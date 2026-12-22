package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestAudioFile(t *testing.T) {
	ctx := context.Background()
	data, err := os.ReadFile("../../testdata/speech.wav")
	if err != nil {
		t.Fatal(err)
	}
	want, err := audioFile(ctx, "-", bytes.NewReader(data), 16000, 3)
	if err != nil || len(want) != 37760 {
		t.Fatalf("stdin: %d %v", len(want), err)
	}
	path := filepath.Join(t.TempDir(), "local recording.wav")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	x, err := audioFile(ctx, path, nil, 16000, 3)
	if err != nil || !slices.Equal(want, x) {
		t.Fatal("WAV path differs from stdin", err)
	}
	if _, err := audioFile(ctx, path, nil, 24000, 2); err == nil {
		t.Fatal("overlong recording")
	}
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "flac", "pipe:1")
	cmd.Stdin = bytes.NewReader(data)
	flac, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	got, err := audioFile(ctx, "-", bytes.NewReader(flac), 16000, 3)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("FLAC: %d samples %v", len(got), err)
	}
	if _, err := audioFile(ctx, "-", bytes.NewReader(flac), 16000, 2); err == nil {
		t.Fatal("overlong FLAC")
	}
}

func TestAudioCLI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	output := filepath.Join(dir, "existing.wav")
	if err := os.WriteFile(output, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, cmd := range []string{"speech", "transcribe"} {
		if err := runAudio(cmd, nil, bytes.NewReader(nil), io.Discard); err == nil {
			t.Fatal("missing input")
		}
		args := []string{"-model", dir, "-input", "../../testdata/speech.wav"}
		if cmd == "speech" {
			args = []string{"-model", dir, "-input", "Hello.", "-output", output}
		}
		if err := runAudio(cmd, args, bytes.NewReader(nil), io.Discard); !errors.Is(err, engine.ErrInvalidRequest) {
			t.Fatalf("wrong task %s: %v", cmd, err)
		}
	}
	b, err := os.ReadFile(output)
	if err != nil || string(b) != "keep" {
		t.Fatal("failed synthesis changed output")
	}
}
