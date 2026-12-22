package engine

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/chatterbox"
	"github.com/adrianliechti/wingman-engine/internal/cpu"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
)

func TestAudioDetection(t *testing.T) {
	for _, tc := range []struct{ file, data, arch string }{
		{chatterbox.Checkpoint, "", chatterbox.Architecture},
		{"config.json", `{"model_type":"whisper","d_model":64}`, whisper.Architecture},
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, tc.file), []byte(tc.data), 0600); err != nil {
			t.Fatal(err)
		}
		report, err := Inspect(dir)
		if err != nil || report.Supported || report.Architecture != tc.arch || report.Reason == "" {
			t.Fatalf("incomplete model: %+v %v", report, err)
		}
		if _, err := Open(dir, Options{Bits: 4}); !errors.Is(err, ErrSourceWeights) {
			t.Fatalf("expected source weights: %v", err)
		}
		for _, opt := range []Options{{MTP: true}, {KVBits: 8}, {Context: 32}, {ExpertBits: 4}, {DraftTree: true}} {
			if _, err := Open(dir, opt); err == nil || !strings.Contains(err.Error(), "speech models") {
				t.Fatalf("invalid audio options: %+v %v", opt, err)
			}
		}
	}
}

func TestSpeechLifecycle(t *testing.T) {
	for _, arch := range []string{chatterbox.Architecture, whisper.Architecture} {
		e := &Engine{slot: make(chan struct{}, 1)}
		e.cfg.Type = arch
		var invoke func(context.Context) error
		if arch == chatterbox.Architecture {
			e.speech = new(chatterbox.Model)
			if _, err := e.Transcribe(context.Background(), TranscribeRequest{}); !errors.Is(err, ErrInvalidRequest) {
				t.Fatal(err)
			}
			invoke = func(ctx context.Context) error { _, err := e.Synthesize(ctx, SpeechRequest{}); return err }
		} else {
			e.transcriber = new(whisper.Model)
			e.transcriber.Device = cpu.NewEncoderDevice(&e.transcriber.Weights)
			if _, err := e.Synthesize(context.Background(), SpeechRequest{}); !errors.Is(err, ErrInvalidRequest) {
				t.Fatal(err)
			}
			invoke = func(ctx context.Context) error { _, err := e.Transcribe(ctx, TranscribeRequest{}); return err }
		}
		if err := invoke(context.Background()); !errors.Is(err, ErrInvalidRequest) {
			t.Fatalf("%s invalid input: %v", arch, err)
		}
		if err := e.acquire(context.Background(), e.Task()); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		go func() { done <- invoke(ctx) }()
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatalf("queued cancellation: %v", err)
		}
		e.release()
		e.Close()
		e.Close()
		if err := invoke(context.Background()); err == nil || !strings.Contains(err.Error(), "closed") {
			t.Fatalf("after Close: %v", err)
		}
	}
}
