package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/audio"
)

func runAudio(command string, args []string, stdin io.Reader, stdout io.Writer) error {
	f := flag.NewFlagSet(command, flag.ContinueOnError)
	var o engine.Options
	var req engine.SpeechRequest
	var tr engine.TranscribeRequest
	var input, reference, output string
	var jsonOutput bool
	model := "whisper-large-v3-turbo"
	if command == "speech" {
		model = "chatterbox-turbo"
		f.StringVar(&req.Input, "input", "", "English text to speak")
		f.StringVar(&req.Input, "prompt", "", "alias for -input")
		f.StringVar(&reference, "reference", "", "optional reference recording longer than 5 seconds (- for stdin)")
		f.StringVar(&output, "output", "speech.wav", "output WAV path or - for stdout")
		f.IntVar(&req.MaxTokens, "max-tokens", 0, "maximum total speech codes (25 per second, default 1000 per passage)")
		f.Float64Var(&req.Temperature, "temperature", 0.8, "sampling temperature, zero for greedy decoding")
		f.Float64Var(&req.TopP, "top-p", 0.95, "nucleus probability, zero disables")
		f.IntVar(&req.TopK, "top-k", 1000, "sample among the K most likely codes, zero disables")
		f.Float64Var(&req.RepetitionPenalty, "repetition-penalty", 1.2, "speech code repetition penalty, one disables")
		f.Uint64Var(&req.Seed, "seed", 0, "sampling and vocoder seed")
	} else {
		f.StringVar(&input, "input", "", "recording to transcribe or - for stdin")
		f.StringVar(&tr.Language, "language", "", "language code, default auto-detect")
		f.StringVar(&tr.Prompt, "prompt", "", "prior transcript context")
		f.BoolVar(&tr.Timestamps, "timestamps", false, "include segment timestamps in JSON output")
		f.BoolVar(&jsonOutput, "json", false, "include language and duration in JSON output")
	}
	f.StringVar(&model, "model", model, "snapshot name or directory")
	f.StringVar(&o.Backend, "backend", "cpu", "cpu, metal or cuda")
	f.IntVar(&o.Bits, "bits", 0, "source weights only (0)")
	f.IntVar(&o.Context, "context", 0, "fixed model context (0)")
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected argument %q", f.Arg(0))
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	var err error
	if command == "speech" {
		if strings.TrimSpace(req.Input) == "" || output == "" {
			return fmt.Errorf("expected -input TEXT [-output FILE.wav]")
		}
		if reference != "" {
			req.Reference, err = audioFile(ctx, reference, stdin, engine.SpeechSampleRate, 60)
		}
	} else {
		if input == "" {
			return fmt.Errorf("expected -input FILE or -input -")
		}
		tr.Audio, err = audioFile(ctx, input, stdin, engine.TranscriptionSampleRate, 3600)
	}
	if err != nil {
		return err
	}
	e, err := engine.Open(model, o)
	if err != nil {
		return err
	}
	defer e.Close()
	if command == "speech" {
		result, err := e.Synthesize(ctx, req)
		if err != nil {
			return err
		}
		if !result.Watermarked {
			fmt.Fprintln(os.Stderr, "Perth checkpoint missing. Audio has no watermark. Use task download REPO=ResembleAI/chatterbox-turbo to include it.")
		}
		if output == "-" {
			_, err = stdout.Write(result.WAV())
			return err
		}
		return os.WriteFile(output, result.WAV(), 0644)
	}
	result, err := e.Transcribe(ctx, tr)
	if err != nil {
		return err
	}
	if jsonOutput || tr.Timestamps {
		return json.NewEncoder(stdout).Encode(result)
	}
	_, err = fmt.Fprintln(stdout, result.Text)
	return err
}

func audioFile(ctx context.Context, path string, stdin io.Reader, rate, seconds int) ([]float32, error) {
	const maxBytes = 256 << 20
	src := stdin
	if path != "-" {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		src = f
	}
	data, err := io.ReadAll(io.LimitReader(src, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxBytes {
		return nil, fmt.Errorf("audio exceeds %d MiB", maxBytes>>20)
	}
	return audio.Decode(ctx, data, rate, seconds*rate)
}
