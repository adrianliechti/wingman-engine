package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"iter"
	"log"
	"net/http"
	"os/exec"
	"strconv"
	"strings"
	"sync"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman/config"
	"github.com/adrianliechti/wingman/pkg/policy/noop"
	"github.com/adrianliechti/wingman/pkg/provider"
	openai "github.com/adrianliechti/wingman/server/openai/audio"
	"github.com/adrianliechti/wingman/server/openai/models"
	"github.com/go-chi/chi/v5"
)

type audioEngine interface {
	Task() string
	Synthesize(context.Context, engine.SpeechRequest) (engine.SpeechResult, error)
	Transcribe(context.Context, engine.TranscribeRequest) (engine.Transcription, error)
}

type audioAPI struct {
	name  string
	model audioEngine
	warn  sync.Once
}

func audioHandler(name string, model audioEngine) http.Handler {
	cfg := &config.Config{Policy: noop.New()}
	api := &audioAPI{name: name, model: model}
	switch model.Task() {
	case "speech":
		cfg.RegisterSynthesizer(name, api)
	case "transcribe":
		cfg.RegisterTranscriber(name, api)
	}
	r := chi.NewMux()
	r.Route("/v1", func(r chi.Router) {
		models.New(cfg).Attach(r)
		openai.New(cfg).Attach(r)
	})
	return http.MaxBytesHandler(r, 25<<20)
}

func audioError(err error) error {
	if errors.Is(err, engine.ErrInvalidRequest) {
		return provider.InvalidRequest(err)
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return modelError(err)
}

func (a *audioAPI) Synthesize(ctx context.Context, input string, opts *provider.SynthesizeOptions) iter.Seq2[*provider.Synthesis, error] {
	return func(yield func(*provider.Synthesis, error) bool) {
		if opts == nil {
			opts = &provider.SynthesizeOptions{}
		}
		if opts.Instructions != "" || opts.Speed != nil && *opts.Speed != 1 {
			yield(nil, provider.InvalidRequest(errors.New("Chatterbox Turbo supports normal speed and no extra instructions")))
			return
		}
		req := engine.SpeechRequest{Input: input, ModelSampling: true}
		if opts.Voice != "" && opts.Voice != "default" {
			// Never interpret a client-provided voice as a path or remote URL.
			raw, ok := strings.CutPrefix(opts.Voice, "data:audio/wav;base64,")
			if !ok {
				yield(nil, provider.InvalidRequest(errors.New("voice must be default or a base64 WAV data URL")))
				return
			}
			b, err := base64.StdEncoding.DecodeString(raw)
			if err == nil {
				req.Reference, err = engine.DecodeWAV(b, engine.SpeechSampleRate, 60*engine.SpeechSampleRate)
			}
			if err != nil {
				yield(nil, provider.InvalidRequest(err))
				return
			}
		}
		format := opts.Format
		if format == "" {
			format = "wav"
		}
		mime := map[string]string{"wav": "audio/wav", "pcm": "audio/pcm", "mp3": "audio/mpeg", "aac": "audio/aac", "opus": "audio/ogg", "flac": "audio/flac"}[format]
		if mime == "" {
			yield(nil, provider.InvalidRequest(fmt.Errorf("unsupported response_format %q", format)))
			return
		}
		var cmd *exec.Cmd
		if format != "wav" && format != "pcm" {
			if format == "aac" {
				format = "adts"
			}
			cmd = exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0", "-f", format, "pipe:1")
			if cmd.Err != nil {
				yield(nil, provider.InvalidRequest(errors.New("compressed speech requires ffmpeg, use wav or pcm")))
				return
			}
		}
		result, err := a.model.Synthesize(ctx, req)
		if err != nil {
			yield(nil, audioError(err))
			return
		}
		if !result.Watermarked {
			a.warn.Do(func() {
				log.Printf("%s is generating unwatermarked speech. Use task download REPO=ResembleAI/chatterbox-turbo to include Perth.", a.name)
			})
		}
		var data []byte
		switch {
		case cmd != nil:
			cmd.Stdin = bytes.NewReader(result.WAV())
			data, err = cmd.Output()
			if err != nil {
				yield(nil, audioError(err))
				return
			}
		case format == "pcm":
			data = result.PCM()
		default:
			data = result.WAV()
		}
		yield(&provider.Synthesis{Model: a.name, ContentType: mime, Content: data}, nil)
	}
}

func (a *audioAPI) Transcribe(ctx context.Context, file provider.File, opts *provider.TranscribeOptions) iter.Seq2[*provider.Transcription, error] {
	return func(yield func(*provider.Transcription, error) bool) {
		if opts == nil {
			opts = &provider.TranscribeOptions{}
		}
		if len(opts.Languages) > 1 || opts.Diarize || len(opts.Speakers) > 0 || len(opts.Keywords) > 0 || opts.ChunkingStrategy != "" && opts.ChunkingStrategy != "auto" {
			yield(nil, provider.InvalidRequest(errors.New("Whisper accepts one language and an optional prompt with automatic chunking and no diarization")))
			return
		}
		wav, err := audio.Decode(ctx, file.Content, engine.TranscriptionSampleRate, 3600*engine.TranscriptionSampleRate)
		if err != nil {
			if ctx.Err() != nil {
				yield(nil, ctx.Err())
				return
			}
			yield(nil, provider.InvalidRequest(err))
			return
		}
		req := engine.TranscribeRequest{Audio: wav, Prompt: opts.Instructions, Timestamps: opts.Timestamps}
		if len(opts.Languages) == 1 {
			req.Language = opts.Languages[0]
		}
		result, err := a.model.Transcribe(ctx, req)
		if err != nil {
			yield(nil, audioError(err))
			return
		}
		reply := &provider.Transcription{Model: a.name, Text: result.Text, Language: result.Language, Duration: result.Duration}
		for i, s := range result.Segments {
			reply.Segments = append(reply.Segments, provider.TranscriptionSegment{
				ID: strconv.Itoa(i), Start: s.Start, End: s.End, Text: s.Text,
			})
		}
		yield(reply, nil)
	}
}
