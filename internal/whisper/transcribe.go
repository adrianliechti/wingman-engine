package whisper

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// Request uses mono 16 kHz samples. Language is an ISO language code or
// empty for automatic detection. Prompt supplies prior transcript context.
type Request struct {
	Audio            []float32
	Language, Prompt string
	Timestamps       bool
}

type Result struct {
	Text     string    `json:"text"`
	Language string    `json:"language"`
	Duration float64   `json:"duration"`
	Segments []Segment `json:"segments,omitempty"`
}

type Segment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

func (m *Model) Transcribe(ctx context.Context, req Request) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if len(req.Audio) == 0 {
		return Result{}, fmt.Errorf("%w: missing audio", model.ErrInvalidRequest)
	}
	language := strings.ToLower(strings.TrimSpace(req.Language))
	if language == "auto" {
		language = ""
	}
	if _, ok := m.lang[language]; !ok && language != "" {
		return Result{}, fmt.Errorf("%w: unknown Whisper language %q", model.ErrInvalidRequest, req.Language)
	}
	var prompt []int
	if text := strings.TrimSpace(req.Prompt); text != "" {
		if !utf8.ValidString(text) || len(text) > 128*Context/2 {
			return Result{}, fmt.Errorf("%w: expected UTF-8 Whisper prompt of up to %d tokens", model.ErrInvalidRequest, Context/2-1)
		}
		prompt = m.bpe.Encode(" " + text)
		if len(prompt) >= Context/2 {
			return Result{}, fmt.Errorf("%w: Whisper prompt exceeds %d tokens", model.ErrInvalidRequest, Context/2-1)
		}
	}
	result := Result{Language: language, Duration: float64(len(req.Audio)) / audio.SampleRate}
	r := run{Model: m, Run: m.Start(ctx)}
	defer r.Finish()
	var transcript strings.Builder
	times := req.Timestamps || len(req.Audio) > audio.WindowSamples
	for start := 0; start < len(req.Audio); {
		if err := ctx.Err(); err != nil {
			return Result{}, err
		}
		wav := req.Audio[start:min(start+audio.WindowSamples, len(req.Audio))]
		var peak float32
		for _, v := range wav {
			peak = max(peak, v, -v)
		}
		if math.IsNaN(float64(peak)) || math.IsInf(float64(peak), 0) {
			return Result{}, fmt.Errorf("%w: non-finite audio", model.ErrInvalidRequest)
		}
		if peak == 0 {
			start += len(wav)
			continue
		}
		encoded := r.encode(audio.LogMel(wav, audio.WindowSamples, sourceFrames*2))
		if !r.OK() {
			return Result{}, r.Err
		}
		r.prepare(encoded)
		ids := r.decode(&result.Language, prompt, times)
		if !r.OK() {
			return Result{}, r.Err
		}
		spans, advance := splitWindow(ids, len(wav), start+len(wav) < len(req.Audio))
		for _, span := range spans {
			var text strings.Builder
			for _, id := range span.tokens {
				text.WriteString(m.bpe.Piece(id))
			}
			s := strings.ToValidUTF8(text.String(), "\uFFFD")
			if strings.TrimSpace(s) == "" {
				continue
			}
			transcript.WriteString(s)
			if req.Timestamps {
				result.Segments = append(result.Segments, Segment{
					Start: float64(start+span.from) / audio.SampleRate,
					End:   float64(start+span.to) / audio.SampleRate,
					Text:  strings.TrimSpace(s),
				})
			}
		}
		start += advance
	}
	result.Text = strings.TrimSpace(transcript.String())
	return result, nil
}

func (r *run) decode(language *string, prompt []int, times bool) []int {
	// Detect language from the start token alone. Prompt text follows
	// <|startofprev|> and must not influence the language decision.
	var logits []float32
	if *language == "" {
		logits = r.step(sot)
		if !r.OK() {
			return nil
		}
		best := sot + 1
		for id := sot + 2; id < transcribe-1; id++ {
			if logits[id] > logits[best] {
				best = id
			}
		}
		*language = strings.Trim(r.bpe.Piece(best), "<|>")
	}
	if len(prompt) > 0 {
		r.pos = 0
		logits = r.step(slices.Concat([]int{prev}, prompt, []int{sot})...)
	} else if logits == nil {
		logits = r.step(sot)
	}
	if !r.OK() {
		return nil
	}
	silence := probability(logits, noSpeech)
	prefix := []int{r.lang[*language], transcribe}
	if !times {
		prefix = append(prefix, noTimes)
	}
	logits = r.step(prefix...)
	var out []int
	var logprob float64
	for r.OK() {
		id, p := r.next(logits, out, times)
		if id < 0 {
			r.Err = fmt.Errorf("invalid Whisper logits")
			return nil
		}
		if id == eot {
			break
		}
		logprob += math.Log(p)
		out = append(out, id)
		if r.pos == Context {
			break
		}
		logits = r.step(id)
	}
	// Use the no-speech score together with transcript confidence. A
	// confident transcription can still start with a long pause.
	if silence > 0.6 && logprob < -float64(len(out)) {
		return nil
	}
	return out
}

func probability(logits []float32, id int) float64 {
	peak := slices.Max(logits)
	var total float64
	for _, x := range logits {
		total += math.Exp(float64(x - peak))
	}
	return math.Exp(float64(logits[id]-peak)) / total
}

func (m *Model) next(logits []float32, ids []int, times bool) (int, float64) {
	neg := float32(math.Inf(-1))
	for _, id := range m.suppressed {
		logits[id] = neg
	}
	if len(ids) == 0 {
		for _, id := range m.first {
			logits[id] = neg
		}
	}
	// Language, task and control tokens are prompt-only.
	for i := sot; i < timeStart; i++ {
		logits[i] = neg
	}
	if times {
		timestampRules(logits, ids, m.maxInitial)
	} else {
		logits = logits[:eot+1]
	}
	peak := slices.Max(logits)
	if math.IsNaN(float64(peak)) || math.IsInf(float64(peak), 0) {
		return -1, 0
	}
	id := slices.Index(logits, peak)
	return id, probability(logits, id)
}

// Whisper timestamps occur in end/start pairs. They cannot move backwards,
// and the end of a non-empty segment must be later than its start.
func timestampRules(x []float32, ids []int, maxInitial int) {
	mask := func(a []float32) {
		for i := range a {
			a[i] = float32(math.Inf(-1))
		}
	}
	n := len(ids)
	if n == 0 {
		mask(x[:timeStart])
		mask(x[timeStart+maxInitial+1:])
		return
	}
	last := ids[n-1] >= timeStart
	before := n == 1 || ids[n-2] >= timeStart
	if last && before {
		mask(x[timeStart:])
		return
	}
	if last {
		mask(x[:eot])
	}
	for i := n - 1; i >= 0; i-- {
		if id := ids[i]; id >= timeStart {
			if !last {
				id++
			}
			mask(x[timeStart:id])
			break
		}
	}
	// Prefer a timestamp if the total probability of timestamps exceeds
	// that of the most likely text token.
	text := slices.Max(x[:timeStart])
	peak := slices.Max(x[timeStart:])
	if math.IsInf(float64(peak), -1) {
		return
	}
	var mass float64
	for _, v := range x[timeStart:] {
		mass += math.Exp(float64(v - peak))
	}
	if float64(peak)+math.Log(mass) > float64(text) {
		mask(x[:timeStart])
	}
}

type span struct {
	from, to int
	tokens   []int
}

// Timestamp ticks are 20 ms. When a window ends on an unfinished segment,
// re-encode from the last complete boundary so the next window sees the
// entire utterance. Always advance even if no boundaries were predicted.
func splitWindow(ids []int, samples int, more bool) ([]span, int) {
	var spans []span
	from, begin := 0, 0
	for i, id := range ids {
		if id < timeStart {
			continue
		}
		to := min(samples, (id-timeStart)*320)
		if i > begin && to > from {
			spans = append(spans, span{from, to, ids[begin:i]})
		}
		from, begin = to, i+1
	}
	if more && len(spans) > 0 && (begin < len(ids) || len(ids) > 1 && ids[len(ids)-2] >= timeStart) {
		if end := spans[len(spans)-1].to; end >= audio.SampleRate {
			return spans, end
		}
	}
	if begin < len(ids) && from < samples {
		spans = append(spans, span{from, samples, ids[begin:]})
	}
	return spans, samples
}
