package engine

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/cpu"
	"github.com/adrianliechti/wingman-engine/internal/voxtral"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
)

func TestAudioDetection(t *testing.T) {
	for _, tc := range []struct{ file, data, arch string }{
		{"params.json", `{"model_type":"voxtral_tts"}`, voxtral.TTS},
		{"config.json", `{"model_type":"voxtral_realtime"}`, voxtral.Realtime},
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
	for _, arch := range []string{voxtral.TTS, whisper.Architecture} {
		e := &Engine{slot: make(chan struct{}, 1)}
		e.cfg.Type = arch
		var invoke func(context.Context) error
		if arch == voxtral.TTS {
			e.synthesizer = new(voxtral.Synthesizer)
			if _, err := e.Transcribe(context.Background(), TranscribeRequest{}); !errors.Is(err, ErrInvalidRequest) {
				t.Fatal(err)
			}
			invoke = func(ctx context.Context) error { _, err := e.Synthesize(ctx, SpeechRequest{}); return err }
		} else {
			m := new(whisper.Model)
			m.Device = cpu.NewEncoderDevice(&m.Weights)
			e.transcriber = m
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
