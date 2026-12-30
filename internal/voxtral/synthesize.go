package voxtral

import (
	"context"
	"fmt"
	"iter"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

type frame [1 + acousticCodes]int

func (m *Synthesizer) prompt(req model.SpeechRequest) ([]float32, error) {
	if strings.TrimSpace(req.Input) == "" || !utf8.ValidString(req.Input) {
		return nil, invalid("expected nonempty UTF-8 speech text")
	}
	name := strings.ToLower(req.Voice)
	if name == "" || name == "default" {
		name = DefaultVoice
	}
	if !slices.Contains(m.Voices, name) {
		return nil, invalid("unknown voice %q, choose one of %s", name, strings.Join(m.Voices, ", "))
	}
	// The model sees the selected voice between [BEGIN_AUDIO] and
	// [NEXT_AUDIO_TEXT], followed by text and a fresh audio segment.
	limit := SpeechContext - req.MaxTokens - m.voiceRows[name] - 5
	text := m.tok.Encode(req.Input)
	if len(text) > limit {
		return nil, invalid("speech text needs %d tokens, maximum %d for this voice and output budget", len(text), limit)
	}
	ids := append([]int{1, 25, 36}, text...)
	ids = append(ids, 35, 25)
	rows, err := m.embeddings.ReadRows(ids)
	if err != nil {
		return nil, err
	}
	speaker, err := m.voice(name, true)
	if err != nil {
		return nil, err
	}
	h := m.text.input.width
	return slices.Concat(rows[:2*h], speaker, rows[2*h:]), nil
}

// Project the seven sinusoidal time embeddings once per model.
func (m *Synthesizer) timeRows(r *audio.Run) error {
	if m.times != nil {
		return nil
	}
	h := m.time.In
	x := make([]float32, h*flowSteps)
	for i := range flowSteps {
		row := x[i*h:][:h]
		for j := range h / 2 {
			s, c := math.Sincos(float64(i) / flowSteps * math.Pow(10000, -2*float64(j)/float64(h)))
			row[j], row[j+h/2] = float32(c), float32(s)
		}
	}
	y := r.Linear(x, m.time)
	if r.OK() {
		m.times = y
	}
	return r.Err
}

// The text decoder predicts the semantic code greedily. Each frame starts
// from independent Gaussian noise, then integrates a learned velocity field
// with classifier-free guidance before quantizing the 36 acoustic channels.
func (m *Synthesizer) sample(r *audio.Run, hidden []float32, guidance float32, rng *rand.Rand) (frame, error) {
	var code frame
	logits := r.Linear(hidden, m.semantic)
	if !r.OK() {
		return code, r.Err
	}
	code[0] = 1
	for i := 2; i < m.semanticSize+specialCodes; i++ {
		if logits[i] > logits[code[0]] {
			code[0] = i
		}
	}
	if v := float64(logits[code[0]]); math.IsNaN(v) || math.IsInf(v, 0) {
		return code, fmt.Errorf("invalid Voxtral semantic scores")
	}
	if code[0] == 1 {
		return code, nil
	}
	h := m.flow.input.width
	batch := make([]float32, 6*h)
	copy(batch[2*h:3*h], r.Linear(hidden, m.condition))
	input, velocity := r.Read(m.input.W), r.Read(m.velocity.W)
	if !r.OK() {
		return code, r.Err
	}
	var x, v, u [acousticCodes]float32
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for i := range flowSteps {
		// Input and time are identical for both branches. The second
		// branch substitutes zeros for the projected text state.
		dense.Multiply(batch[:h], x[:], input, 1, h, acousticCodes)
		copy(batch[h:2*h], m.times[i*h:])
		copy(batch[3*h:5*h], batch[:2*h])
		out, err := m.flow.forward(r.Ctx, batch, 0)
		if err != nil {
			return code, err
		}
		dense.Multiply(v[:], out[:h], velocity, 1, acousticCodes, h)
		dense.Multiply(u[:], out[3*h:4*h], velocity, 1, acousticCodes, h)
		for j := range x {
			x[j] += (guidance*v[j] + (1-guidance)*u[j]) / flowSteps
		}
	}
	for j, z := range x {
		if !(z >= -math.MaxFloat32 && z <= math.MaxFloat32) {
			return code, fmt.Errorf("non-finite acoustic sample")
		}
		value := (min(1, max(-1, z)) + 1) * (acousticLevels - 1) / 2
		code[j+1] = int(math.RoundToEven(float64(value))) + specialCodes
	}
	return code, nil
}

// Sum the codebook rows to obtain the next token's input. Only the end
// of the whole embedding table is padded to a multiple of 128.
func (m *Synthesizer) embedFrame(code frame) ([]float32, error) {
	for i := range acousticCodes {
		code[i+1] += m.semanticSize + specialCodes + i*(acousticLevels+specialCodes)
	}
	rows, err := m.feedback.ReadRows(code[:])
	if err != nil {
		return nil, err
	}
	h := m.text.input.width
	x := rows[:h]
	for i := 1; i < len(code); i++ {
		audio.Add(x, rows[i*h:][:h])
	}
	return x, nil
}

func (m *Synthesizer) Synthesize(ctx context.Context, req model.SpeechRequest) iter.Seq2[model.Synthesis, error] {
	return func(yield func(model.Synthesis, error) bool) {
		err := m.generate(ctx, req, func(samples []float32) bool {
			return yield(model.Synthesis{Samples: samples, SampleRate: SampleRate}, nil)
		})
		if err != nil {
			yield(model.Synthesis{}, err)
		}
	}
}

func (m *Synthesizer) generate(ctx context.Context, req model.SpeechRequest, emit func([]float32) bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if req.MaxTokens == 0 {
		req.MaxTokens = MaxSpeechTokens
	}
	if req.Guidance == 0 {
		req.Guidance = 1.2
	}
	if req.MaxTokens < 1 || req.MaxTokens > MaxSpeechTokens {
		return invalid("speech frame limit must be between 1 and %d", MaxSpeechTokens)
	}
	if !(req.Guidance > 0 && req.Guidance <= math.MaxFloat32) {
		return invalid("speech guidance must be positive and finite")
	}
	x, err := m.prompt(req)
	if err != nil {
		return err
	}
	r := m.Start(ctx)
	defer r.Finish()
	if err := m.timeRows(&r); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(req.Seed, 0))
	var history codecHistory
	// Deliver 400 ms at a time throughout the utterance so a streaming
	// player can use a fixed, small playback buffer.
	codes := make([]frame, 0, 5)
	flush := func() bool {
		wave := m.codec.decode(&r, codes, &history)
		codes = codes[:0]
		if !r.OK() {
			return false
		}
		for _, v := range wave {
			if !(v >= -math.MaxFloat32 && v <= math.MaxFloat32) {
				r.Err = fmt.Errorf("non-finite Voxtral waveform")
				return false
			}
		}
		return emit(wave)
	}
	pos := 0
	for i := range req.MaxTokens {
		hidden, err := m.text.forward(ctx, x, pos)
		if err != nil {
			return err
		}
		pos += len(x) / m.text.input.width
		code, err := m.sample(&r, hidden, float32(req.Guidance), rng)
		if err != nil {
			return err
		}
		if code[0] == 1 {
			if i == 0 {
				return fmt.Errorf("Voxtral produced no speech")
			}
			break
		}
		codes = append(codes, code)
		if len(codes) == cap(codes) && !flush() {
			return r.Err
		}
		if i+1 < req.MaxTokens {
			x, err = m.embedFrame(code)
			if err != nil {
				return err
			}
		}
	}
	if len(codes) > 0 {
		flush()
	}
	return r.Err
}
