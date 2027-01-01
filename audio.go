package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/voxtral"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const (
	SpeechSampleRate        = voxtral.SampleRate
	TranscriptionSampleRate = audio.SampleRate
)

type SpeechRequest = model.SpeechRequest
type TranscribeRequest = model.TranscribeRequest
type Transcription = model.Transcription
type TranscriptSegment = model.TranscriptSegment

// SpeechResult holds mono floating-point audio at SampleRate Hz.
type SpeechResult model.Synthesis

// WAV returns a complete PCM16 WAV file.
func (s SpeechResult) WAV() []byte { return audio.WAV(s.Samples, s.SampleRate) }

// PCM returns signed 16-bit little-endian samples without a header.
func (s SpeechResult) PCM() []byte { return audio.PCM16(s.Samples) }

// DecodeWAV mixes a PCM or floating-point WAV to mono and resamples it
// at the requested sample rate. Limit is in output samples.
func DecodeWAV(data []byte, rate, limit int) ([]float32, error) {
	return audio.DecodeWAV(data, rate, limit)
}

func inspectAudio(dir, arch string) Report {
	r := Report{Architecture: arch}
	var base *audio.Base
	switch arch {
	case voxtral.TTS:
		m, err := voxtral.OpenTTS(dir)
		if err != nil {
			r.Reason = err.Error()
			return r
		}
		defer m.Close()
		base = &m.Base
		r.Voices = m.Voices
		r.SpeechGeneration, r.SampleRate, r.ContextLimit = true, SpeechSampleRate, voxtral.SpeechContext
	case voxtral.Realtime:
		m, err := voxtral.OpenRealtime(dir)
		if err != nil {
			r.Reason = err.Error()
			return r
		}
		defer m.Close()
		base = &m.Base
		r.Transcription, r.SampleRate, r.ContextLimit = true, TranscriptionSampleRate, m.Limit
		r.StreamingTranscription = true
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
	var base *audio.Base
	var bind func(voxtral.Bind) error
	switch c.Type {
	case voxtral.Realtime:
		m, err := voxtral.OpenRealtime(dir)
		if err != nil {
			return nil, err
		}
		e.transcriber, base, bind = m, &m.Base, m.Bind
	case voxtral.TTS:
		m, err := voxtral.OpenTTS(dir)
		if err != nil {
			return nil, err
		}
		e.synthesizer, base, bind = m, &m.Base, m.Bind
	case whisper.Architecture:
		m, err := whisper.Open(dir)
		if err != nil {
			return nil, err
		}
		e.transcriber, base = m, &m.Base
	default:
		return nil, fmt.Errorf("unsupported audio model %q", c.Type)
	}

	var err error
	base.Device, err = newEncoderDevice(o.Backend, &base.Weights)
	if err == nil && bind != nil {
		err = bind(func(p *graph.Program) (graph.Executor, error) {
			o.Context = p.Config.MaxLen
			if o.Backend == "" || o.Backend == "cpu" {
				return newCPU(p, o)
			}
			return newGPU(p, o)
		})
	}
	if err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

// Synthesize speaks text with one of Voxtral's preset voices. Each
// result owns its samples. Inspect lists the names in Report.Voices.
func (e *Engine) Synthesize(ctx context.Context, req SpeechRequest) (SpeechResult, error) {
	var out SpeechResult
	for part, err := range e.SynthesizeStream(ctx, req) {
		if err != nil {
			return SpeechResult{}, err
		}
		out.SampleRate = part.SampleRate
		out.Samples = append(out.Samples, part.Samples...)
	}
	return out, nil
}

// SynthesizeStream yields consecutive mono 24 kHz audio chunks. Concatenate
// samples or PCM bytes in order. Ending iteration stops generation.
func (e *Engine) SynthesizeStream(ctx context.Context, req SpeechRequest) iter.Seq2[SpeechResult, error] {
	return func(yield func(SpeechResult, error) bool) {
		live, err := e.acquireTask(ctx, "speech")
		if err != nil {
			yield(SpeechResult{}, err)
			return
		}
		defer e.releaseTask(live)
		for part, err := range live.synthesizer.Synthesize(ctx, req) {
			if !yield(SpeechResult(part), err) || err != nil {
				return
			}
		}
	}
}

// Transcribe recognizes speech in mono 16 kHz audio, optionally returning
// segment timestamps in seconds relative to the start of the recording.
func (e *Engine) Transcribe(ctx context.Context, req TranscribeRequest) (Transcription, error) {
	live, err := e.acquireTask(ctx, "transcribe")
	if err != nil {
		return Transcription{}, err
	}
	defer e.releaseTask(live)
	return live.transcriber.Transcribe(ctx, req)
}

// StreamsTranscription reports whether the active model accepts incremental audio.
func (e *Engine) StreamsTranscription() bool {
	_, ok := e.transcriber.(model.StreamingTranscriber)
	return ok
}

// TranscribeStream emits incremental UTF-8 text from a streaming recognizer.
// Supply mono 16 kHz PCM in any chunk size, or pass nil for chunks to
// stream the recognition of req.Audio. The input iterator must respect
// cancellation when waiting for audio. Use Transcribe for timestamps.
func (e *Engine) TranscribeStream(ctx context.Context, req TranscribeRequest, chunks iter.Seq2[[]float32, error]) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		live, err := e.acquireTask(ctx, "transcribe")
		if err != nil {
			yield("", err)
			return
		}
		defer e.releaseTask(live)
		stream, ok := live.transcriber.(model.StreamingTranscriber)
		if !ok {
			yield("", fmt.Errorf("%w: model does not support streaming transcription", ErrInvalidRequest))
			return
		}
		stream.TranscribeStream(ctx, req, chunks)(yield)
	}
}
