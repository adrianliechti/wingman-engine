package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"iter"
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
	var input, output string
	var jsonOutput, stream, pcm bool
	model := "whisper-large-v3-turbo"
	if command == "speech" {
		model = "Voxtral-4B-TTS-2603"
		f.StringVar(&req.Input, "input", "", "text to speak")
		f.StringVar(&req.Input, "prompt", "", "alias for -input")
		f.StringVar(&req.Voice, "voice", "casual_male", "Voxtral preset voice (see inspect)")
		f.StringVar(&output, "output", "", "output WAV path (default speech.wav) or - for stdout")
		f.BoolVar(&pcm, "pcm", false, "stream raw 24 kHz mono PCM16 little-endian audio to stdout")
		f.IntVar(&req.MaxTokens, "max-tokens", 0, "maximum number of 80 ms audio frames (default 2048)")
		f.Float64Var(&req.Guidance, "guidance", 1.2, "acoustic classifier-free guidance scale")
		f.Uint64Var(&req.Seed, "seed", 0, "acoustic noise seed")
	} else {
		f.StringVar(&input, "input", "", "recording to transcribe or - for stdin")
		f.IntVar(&tr.DelayMS, "delay-ms", 0, "Voxtral transcription delay in ms (80 to 1200 in steps of 80, or 2400)")
		f.BoolVar(&stream, "stream", false, "stream Voxtral transcript text as it is decoded")
		f.BoolVar(&pcm, "pcm", false, "stream raw 16 kHz mono PCM16 little-endian audio from stdin")
		f.StringVar(&tr.Language, "language", "", "Whisper language code, default auto-detect")
		f.StringVar(&tr.Prompt, "prompt", "", "Whisper prior transcript context")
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
	ctx := context.Background()
	// An inherited stdin may be a blocking pipe that neither deadlines
	// nor Close can interrupt. Keep the OS's default Ctrl+C behavior when
	// reading stdin. File operations and synthesis can cancel cooperatively.
	if command == "speech" || !pcm && input != "-" {
		var cancel context.CancelFunc
		ctx, cancel = signal.NotifyContext(ctx, os.Interrupt)
		defer cancel()
	}
	var err error
	if command == "speech" {
		if strings.TrimSpace(req.Input) == "" {
			return fmt.Errorf("expected -input TEXT [-output FILE.wav]")
		}
		if pcm && output != "-" && output != "" {
			return fmt.Errorf("-pcm writes raw audio to stdout")
		}
		if output == "" {
			output = "speech.wav"
		}
	} else {
		if pcm && input != "" && input != "-" {
			return fmt.Errorf("-pcm reads raw audio from stdin")
		}
		if (pcm || stream) && (jsonOutput || tr.Timestamps) {
			return fmt.Errorf("streaming transcription returns plain text")
		}
		if !pcm && input == "" {
			return fmt.Errorf("expected -input FILE or -input -")
		}
		if !pcm {
			tr.Audio, err = audioFile(ctx, input, stdin, engine.TranscriptionSampleRate, 3600)
		}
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
		if pcm {
			for part, err := range e.SynthesizeStream(ctx, req) {
				if err != nil {
					return err
				}
				if _, err = stdout.Write(part.PCM()); err != nil {
					return err
				}
			}
			return nil
		}
		result, err := e.Synthesize(ctx, req)
		if err != nil {
			return err
		}
		if output == "-" {
			_, err = stdout.Write(result.WAV())
			return err
		}
		return os.WriteFile(output, result.WAV(), 0644)
	}
	if stream || pcm {
		var chunks iter.Seq2[[]float32, error]
		if pcm {
			chunks = pcmStream(ctx, stdin)
		}
		for text, err := range e.TranscribeStream(ctx, tr, chunks) {
			if err != nil {
				return err
			}
			if _, err = io.WriteString(stdout, text); err != nil {
				return err
			}
		}
		_, err = fmt.Fprintln(stdout)
		return err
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

// pcmStream yields up to 80 ms per read. Preserve odd bytes across short
// reads and reject a truncated final sample.
func pcmStream(ctx context.Context, src io.Reader) iter.Seq2[[]float32, error] {
	return func(yield func([]float32, error) bool) {
		const count = engine.TranscriptionSampleRate * 80 / 1000
		var data [2 * count]byte
		var samples [count]float32
		offset := 0
		for {
			if err := ctx.Err(); err != nil {
				yield(nil, err)
				return
			}
			n, err := src.Read(data[offset:])
			n += offset
			audio.DecodePCM16(samples[:n/2], data[:n])
			if n >= 2 && !yield(samples[:n/2], nil) {
				return
			}
			offset = n % 2
			if offset != 0 {
				data[0] = data[n-1]
			}
			if err != nil {
				if err == io.EOF && offset != 0 {
					err = io.ErrUnexpectedEOF
				}
				if err != io.EOF {
					yield(nil, err)
				}
				return
			}
		}
	}
}
