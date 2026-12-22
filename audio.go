package engine

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/chatterbox"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
)

const (
	SpeechSampleRate        = chatterbox.SampleRate
	TranscriptionSampleRate = audio.SampleRate
)

type SpeechRequest = chatterbox.Request
type TranscribeRequest = whisper.Request
type Transcription = whisper.Result
type TranscriptSegment = whisper.Segment

// SpeechResult holds mono floating-point audio at SampleRate Hz.
type SpeechResult struct {
	Samples     []float32
	SampleRate  int
	Watermarked bool // Perth was applied to the output
}

// WAV returns a complete PCM16 WAV file.
func (s SpeechResult) WAV() []byte { return audio.WAV(s.Samples, s.SampleRate) }

// PCM returns signed 16-bit little-endian samples without a header.
func (s SpeechResult) PCM() []byte { return audio.PCM16(s.Samples) }

// DecodeWAV mixes a PCM or floating-point WAV to mono and resamples it
// for a speech reference or transcription. Limit is in output samples.
func DecodeWAV(data []byte, rate, limit int) ([]float32, error) {
	return audio.DecodeWAV(data, rate, limit)
}

func inspectAudio(dir, arch string) Report {
	r := Report{Architecture: arch}
	var base *audio.Base
	switch arch {
	case chatterbox.Architecture:
		m, err := chatterbox.Open(dir)
		if err != nil {
			r.Reason = err.Error()
			return r
		}
		defer m.Close()
		base = &m.Base
		r.Watermark = m.HasWatermark()
		r.SpeechGeneration, r.SampleRate, r.ContextLimit = true, SpeechSampleRate, chatterbox.MaxTextTokens
	case whisper.Architecture:
		m, err := whisper.Open(dir)
		if err != nil {
			r.Reason = err.Error()
			return r
		}
		defer m.Close()
		base = &m.Base
		r.Transcription, r.SampleRate, r.ContextLimit = true, TranscriptionSampleRate, whisper.Context
	}
	r.Supported, r.Audio = true, true
	r.SourceBytes, r.Shards, r.Tensors = base.SourceBytes, base.Shards, base.Tensors
	return r
}

func openAudio(dir string, c config, o Options) (*Engine, error) {
	if o.Bits != 0 {
		return nil, ErrSourceWeights
	}
	if o.ExpertBits != 0 || o.ExpertGroupSize != 0 || o.KVBits != 0 && o.KVBits != 32 {
		return nil, errors.New("speech models do not use routed experts or a quantized KV cache")
	}
	if o.MTP || o.DFlash2 != "" || o.DraftTokens != 0 || o.DraftTree || o.Context != 0 {
		return nil, errors.New("speech models have fixed context and do not support speculative decoding")
	}
	e := &Engine{cfg: c, slot: make(chan struct{}, 1)}
	if c.Type == whisper.Architecture {
		m, err := whisper.Open(dir)
		if err != nil {
			return nil, err
		}
		m.Device, err = newEncoderDevice(o.Backend, &m.Weights)
		if err != nil {
			m.Close()
			return nil, err
		}
		e.transcriber = m
		return e, nil
	}
	m, err := chatterbox.Open(dir)
	if err != nil {
		return nil, err
	}
	m.Device, err = newEncoderDevice(o.Backend, &m.Weights)
	if err != nil {
		m.Close()
		return nil, err
	}
	o.Context = m.Program.Config.MaxLen
	if o.Backend == "" || o.Backend == "cpu" {
		m.Decoder, err = newCPU(m.Program, o)
	} else {
		m.Decoder, err = newGPU(m.Program, o)
	}
	if err != nil {
		m.Close()
		return nil, err
	}
	e.speech = m
	return e, nil
}

// Synthesize speaks English text with the built-in voice or a 24 kHz
// mono reference. Each request owns its output samples.
func (e *Engine) Synthesize(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
	if err := e.acquire(ctx, "speech"); err != nil {
		return SpeechResult{}, err
	}
	defer e.release()
	samples, err := e.speech.Generate(ctx, req)
	if err != nil {
		return SpeechResult{}, err
	}
	return SpeechResult{Samples: samples, SampleRate: SpeechSampleRate, Watermarked: e.speech.HasWatermark()}, nil
}

// Transcribe recognizes speech in mono 16 kHz audio, optionally returning
// segment timestamps in seconds relative to the start of the recording.
func (e *Engine) Transcribe(ctx context.Context, req TranscribeRequest) (Transcription, error) {
	if err := e.acquire(ctx, "transcribe"); err != nil {
		return Transcription{}, err
	}
	defer e.release()
	return e.transcriber.Transcribe(ctx, req)
}
