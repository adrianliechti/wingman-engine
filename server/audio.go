package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"os/exec"
	"strconv"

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
	StreamsTranscription() bool
	TranscribeStream(context.Context, engine.TranscribeRequest, iter.Seq2[[]float32, error]) iter.Seq2[string, error]
	SynthesizeStream(context.Context, engine.SpeechRequest) iter.Seq2[engine.SpeechResult, error]
	Synthesize(context.Context, engine.SpeechRequest) (engine.SpeechResult, error)
	Transcribe(context.Context, engine.TranscribeRequest) (engine.Transcription, error)
}

type audioAPI struct {
	name  string
	model audioEngine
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
		if model.StreamsTranscription() {
			r.Get("/realtime", api.realtime)
		}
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
			yield(nil, provider.InvalidRequest(errors.New("Voxtral TTS supports normal speed and no extra instructions")))
			return
		}
		req := engine.SpeechRequest{Input: input, Voice: opts.Voice}
		format := opts.Format
		if format == "" {
			format = "wav"
		}
		mime := map[string]string{"wav": "audio/wav", "pcm": "audio/pcm", "mp3": "audio/mpeg", "aac": "audio/aac", "opus": "audio/ogg", "flac": "audio/flac"}[format]
		if mime == "" {
			yield(nil, provider.InvalidRequest(fmt.Errorf("unsupported response_format %q", format)))
			return
		}
		// PCM chunks can be forwarded immediately. A WAV header needs
		// the complete sample count and compressed formats use FFmpeg.
		if format == "pcm" {
			for result, err := range a.model.SynthesizeStream(ctx, req) {
				if err != nil {
					yield(nil, audioError(err))
					return
				}
				if !yield(&provider.Synthesis{Model: a.name, ContentType: mime, Content: result.PCM()}, nil) {
					return
				}
			}
			return
		}
		var cmd *exec.Cmd
		if format != "wav" {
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
		data := result.WAV()
		if cmd != nil {
			cmd.Stdin = bytes.NewReader(data)
			data, err = cmd.Output()
			if err != nil {
				yield(nil, audioError(err))
				return
			}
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
			yield(nil, provider.InvalidRequest(errors.New("expected at most one language, automatic chunking and no diarization or keywords")))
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
		if a.model.StreamsTranscription() && !req.Timestamps {
			duration := float64(len(wav)) / engine.TranscriptionSampleRate
			sent := false
			for delta, err := range a.model.TranscribeStream(ctx, req, nil) {
				if err != nil {
					yield(nil, audioError(err))
					return
				}
				if !yield(&provider.Transcription{Model: a.name, Text: delta, Duration: duration}, nil) {
					return
				}
				sent = true
			}
			if !sent {
				// Silent recordings still have a duration and model ID.
				yield(&provider.Transcription{Model: a.name, Duration: duration}, nil)
			}
			return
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
