package voxtral

import (
	"context"
	"fmt"
	"iter"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", model.ErrInvalidRequest, fmt.Sprintf(format, args...))
}

// transcript buffers incomplete UTF-8 pieces and trailing spaces between
// tokens. A streaming caller only retains the previous incomplete piece.
type transcript struct {
	emit                func(string) bool
	started, timestamps bool
	pending             string
	text, segment       strings.Builder
	segments            []model.TranscriptSegment
	start, observed     float64
}

func (t *transcript) append(piece string, final bool) bool {
	s := t.pending + piece
	end := 0
	for end < len(s) && (final || utf8.FullRuneInString(s[end:])) {
		_, size := utf8.DecodeRuneInString(s[end:])
		end += size
	}
	complete := strings.TrimRightFunc(s[:end], unicode.IsSpace)
	t.pending = s[len(complete):]
	if !t.started {
		// Discard a run of leading whitespace even if it spans chunks.
		if complete == "" {
			t.pending = s[end:]
		}
		complete = strings.TrimLeftFunc(complete, unicode.IsSpace)
	}
	if complete == "" {
		return true
	}
	t.started = true
	complete = strings.ToValidUTF8(complete, "\uFFFD")
	if t.emit != nil {
		return t.emit(complete)
	}
	t.text.WriteString(complete)
	if t.timestamps {
		t.segment.WriteString(complete)
	}
	return true
}

func (t *transcript) boundary(at float64) {
	if !t.timestamps {
		return
	}
	if text := strings.TrimSpace(t.segment.String()); text != "" {
		// A marker denotes a start, so the next one can follow a long
		// pause. The last spoken piece could only use audio up to observed.
		end := min(at, t.observed)
		t.segments = append(t.segments, model.TranscriptSegment{Start: t.start, End: max(t.start, end), Text: text})
	}
	t.segment.Reset()
	t.start = at
}

type stream struct {
	model                            *Transcriber
	run                              audio.Run
	frontend                         frontend
	output                           transcript
	pcm                              []float32
	pos, prefix, next, samples, pads int
	stopped                          bool
}

// A complete token is 80 ms of PCM with 2.5 ms lookahead. Physical read
// boundaries never alter the STFT, convolution or transformer positions.
func (s *stream) push(samples []float32) error {
	for len(samples) > 0 && !s.stopped {
		if !s.run.OK() {
			return s.run.Err
		}
		count := min(len(samples), cap(s.pcm)-len(s.pcm))
		s.pcm = append(s.pcm, samples[:count]...)
		samples = samples[count:]
		n := (len(s.pcm) - overlap) / samplesPerToken
		if n < 1 || s.pos == 0 && n < s.prefix {
			continue
		}
		if s.pos+n >= 1<<29 {
			return invalid("transcription exceeds position range")
		}
		x, err := s.frontend.encode(&s.run, s.model, s.pcm, s.pos, n)
		if err != nil {
			return err
		}
		s.pcm = s.pcm[:copy(s.pcm, s.pcm[n*samplesPerToken:])]
		if err := s.decode(x); err != nil {
			return err
		}
	}
	return nil
}

func (s *stream) decode(x []float32) error {
	m := s.model
	h, vocab := m.text.input.width, m.text.plan.Config.Vocab
	for len(x) > 0 && !s.stopped {
		n, first := 1, 0
		if s.pos == 0 {
			n, first = s.prefix, s.prefix-1
		} else if s.pads >= 4 {
			// The model predicts runs of padding during pauses. Check
			// several guesses in one forward pass when audio is already
			// available. Never wait for more input just to fill a batch.
			n = min(len(x)/h, 32, 2*s.pads)
		}
		ids := make([]int, n)
		ids[0] = s.next
		for i := 1; i < n; i++ {
			ids[i] = streamPad
		}
		rows, err := m.tokens.ReadRows(ids)
		if err != nil {
			return err
		}
		audio.Add(rows, x[:n*h])
		logits, err := m.text.forward(s.run.Ctx, rows, s.pos)
		if err != nil {
			return err
		}
		s.pos += first
		x = x[first*h:]
		for i := first; i < n; i++ {
			s.pos++
			x = x[h:]
			if err := s.predict(logits[i*vocab:][:vocab]); err != nil {
				return err
			}
			if s.next != streamPad {
				// The next forward overwrites any rejected KV rows. The
				// ring contains a full window plus one batch of spare rows.
				s.pads = 0
				break
			}
			s.pads++
		}
	}
	return nil
}

func (s *stream) predict(logits []float32) error {
	m := s.model
	s.next = 0
	for i, v := range logits {
		if v > logits[s.next] {
			s.next = i
		}
	}
	if v := float64(logits[s.next]); math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("invalid Voxtral token scores")
	}
	switch s.next {
	case 2:
		s.stopped = true
	case streamWord:
		// Word boundaries are predicted at 80 ms resolution. Remove
		// the conditioning delay and clamp markers in the flush tail.
		at := float64((s.pos-s.prefix)*tokenMS) / 1000
		s.output.boundary(min(at, float64(s.samples)/audio.SampleRate))
	default:
		if s.next < len(m.tok.Added) {
			break
		}
		s.output.observed = float64((s.pos-leftPad)*tokenMS) / 1000
		if !s.output.append(m.tok.Piece(s.next), false) {
			s.stopped = true
			s.output.pending = ""
		}
	}
	return nil
}

func (m *Transcriber) Transcribe(ctx context.Context, req model.TranscribeRequest) (model.Transcription, error) {
	return m.transcribe(ctx, req, nil, nil)
}

func (m *Transcriber) TranscribeStream(ctx context.Context, req model.TranscribeRequest, chunks iter.Seq2[[]float32, error]) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		stopped := false
		_, err := m.transcribe(ctx, req, chunks, func(s string) bool {
			stopped = !yield(s, nil)
			return !stopped
		})
		if err != nil && !stopped {
			yield("", err)
		}
	}
}

// Use the same decoder for recordings and live PCM. The optional callback
// receives new, valid UTF-8 text as it is decoded.
func (m *Transcriber) transcribe(ctx context.Context, req model.TranscribeRequest, chunks iter.Seq2[[]float32, error], emit func(string) bool) (model.Transcription, error) {
	var result model.Transcription
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if req.Prompt != "" || req.Language != "" && !strings.EqualFold(req.Language, "auto") {
		return result, invalid("Voxtral Realtime detects the language automatically and does not accept a prompt")
	}
	if chunks != nil && len(req.Audio) > 0 {
		return result, invalid("provide a recording or an audio stream")
	}
	if emit != nil && req.Timestamps {
		return result, invalid("use Transcribe for timestamps")
	}
	if chunks == nil {
		if len(req.Audio) == 0 {
			return result, invalid("missing audio")
		}
		chunks = func(yield func([]float32, error) bool) { yield(req.Audio, nil) }
	}
	ms := req.DelayMS
	if ms == 0 {
		ms = m.delayMS
	}
	if !validDelay(ms) {
		return result, invalid("delay must be a multiple of 80 ms from 80 to 1200, or 2400 ms")
	}
	delay := ms / tokenMS
	s := stream{
		model: m, run: m.Start(ctx), next: 1, prefix: 1 + leftPad + delay,
		pcm:    make([]float32, 200+leftPad*samplesPerToken, overlap+block*samplesPerToken),
		output: transcript{emit: emit, timestamps: req.Timestamps},
	}
	defer s.run.Finish()
	if err := m.condition(ctx, delay); err != nil {
		return result, err
	}
	for samples, err := range chunks {
		if err != nil {
			return result, err
		}
		if err := ctx.Err(); err != nil {
			return result, err
		}
		for _, v := range samples {
			if !(v >= -math.MaxFloat32 && v <= math.MaxFloat32) {
				return result, invalid("non-finite audio sample")
			}
		}
		s.samples += len(samples)
		if err := s.push(samples); err != nil {
			return result, err
		}
		if s.stopped {
			break
		}
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if s.samples == 0 {
		return result, invalid("missing audio")
	}
	// Round up to the next frame and flush the delay plus ten extra
	// predictions. The final predicted token has no subsequent input.
	tail := (samplesPerToken - s.samples%samplesPerToken) % samplesPerToken
	if err := s.push(make([]float32, tail+(delay+10)*samplesPerToken+lookAhead)); err != nil {
		return result, err
	}
	s.output.append("", true)
	result.Duration = float64(s.samples) / audio.SampleRate
	s.output.boundary(result.Duration)
	result.Text, result.Segments = s.output.text.String(), s.output.segments
	return result, ctx.Err()
}
