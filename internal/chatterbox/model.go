// Package chatterbox implements the English Chatterbox Turbo checkpoint.
// The T3 speech-token decoder runs as a regular Wingman graph. S3Gen maps
// its output to a mel spectrogram and finally to mono audio.
package chatterbox

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const (
	Architecture    = "chatterbox_turbo"
	Checkpoint      = "t3_turbo_v1.safetensors"
	SampleRate      = 24000
	MaxTextTokens   = 1024
	MaxSpeechTokens = 1000
	vocabulary      = 50276
	speechCodes     = 6561
	startSpeech     = 6561
	stopSpeech      = 6562
	silence         = 4299
)

type Model struct {
	audio.Base
	Program *graph.Program
	Decoder graph.Executor

	bpe       *tokenizer.BPE
	table     *embeddings
	builtin   *voice
	camp      campPlus
	enc       encoder
	flow      estimator
	voc       *vocoder
	tokenizer *speechTokenizer
	veModel   voiceEncoder
	perth     *watermarker
}

func Open(dir string) (*Model, error) {
	m := new(Model)
	var err error
	m.bpe, err = tokenizer.LoadGPT2(dir, vocabulary)
	if err != nil {
		return nil, fmt.Errorf("chatterbox tokenizer: %w", err)
	}
	m.builtin, err = loadVoice(filepath.Join(dir, "conds.pt"))
	if err != nil {
		return nil, fmt.Errorf("chatterbox built-in voice: %w", err)
	}
	var t3, s3, ve *checkpoint.Snapshot
	for _, file := range []struct {
		name string
		dst  **checkpoint.Snapshot
	}{{Checkpoint, &t3}, {"s3gen_meanflow.safetensors", &s3}, {"ve.safetensors", &ve}} {
		s, err := checkpoint.OpenShard(filepath.Join(dir, file.name))
		if err != nil {
			return nil, err
		}
		*file.dst = s
		m.Tensors += len(s.Tensors)
		m.SourceBytes += s.Size
		m.Shards++
	}
	m.Program, m.table, err = plan(t3)
	if err != nil {
		return nil, err
	}
	b := binder{audio.Binder{Snapshot: s3}}
	m.enc = b.encoder()
	m.flow = b.estimator()
	m.voc = b.vocoder()
	m.tokenizer = b.tokenizer()
	m.camp = b.campPlus()
	b.Snapshot = ve
	m.veModel = b.voiceEncoder()
	if b.Err != nil {
		return nil, b.Err
	}
	if err := m.loadPerth(dir); err != nil {
		return nil, fmt.Errorf("Perth watermark: %w", err)
	}
	return m, nil
}

func (m *Model) Close() {
	if m.Decoder != nil {
		m.Decoder.Close()
	}
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Model{}
}

var punctuation = strings.NewReplacer("…", ", ", ":", ",", "—", "-", "–", "-", "“", "\"", "”", "\"", "‘", "'", "’", "'")

func normalize(text string) string {
	text = strings.Join(strings.Fields(text), " ")
	if text == "" {
		return ""
	}
	first, n := utf8.DecodeRuneInString(text)
	if unicode.IsLower(first) {
		text = string(unicode.ToUpper(first)) + text[n:]
	}
	text = strings.TrimRight(strings.ReplaceAll(punctuation.Replace(text), " ,", ","), " ")
	if !strings.ContainsRune(".!?-,", rune(text[len(text)-1])) {
		text += "."
	}
	return text
}

// Request speaks English text. A reference is optional and must contain
// more than five seconds of mono 24 kHz audio. Only the first 15 s are used.
type Request struct {
	Input             string
	Reference         []float32
	Seed              uint64
	MaxTokens         int     // total speech codes at 25 Hz, zero uses the model limit per passage
	Temperature       float64 // zero for greedy decoding
	TopK              int     // zero disables top-k
	TopP              float64 // zero or one disables top-p
	RepetitionPenalty float64 // default 1.2, one disables the penalty
	ModelSampling     bool    // use Turbo's recommended sampling settings
}

func (q *Request) validate() error {
	if len(q.Input) > 128*MaxTextTokens || !utf8.ValidString(q.Input) || strings.TrimSpace(q.Input) == "" {
		return fmt.Errorf("%w: expected non-empty UTF-8 speech input of up to %d tokens", model.ErrInvalidRequest, MaxTextTokens)
	}
	if q.MaxTokens == 0 {
		q.MaxTokens = MaxSpeechTokens
	}
	if q.MaxTokens < 1 || q.MaxTokens > MaxSpeechTokens {
		return fmt.Errorf("%w: maximum speech tokens must be between 1 and %d", model.ErrInvalidRequest, MaxSpeechTokens)
	}
	if q.ModelSampling {
		q.Temperature, q.TopK, q.TopP, q.RepetitionPenalty = 0.8, 1000, 0.95, 1.2
	}
	if q.TopK == 0 {
		q.TopK = speechVocab
	}
	if q.TopP == 0 {
		q.TopP = 1
	}
	if q.RepetitionPenalty == 0 {
		q.RepetitionPenalty = 1.2
	}
	if !(q.Temperature >= 0 && q.Temperature <= math.MaxFloat32 && q.TopK > 0 && q.TopK <= speechVocab &&
		q.TopP > 0 && q.TopP <= 1 && q.RepetitionPenalty >= math.SmallestNonzeroFloat32 && q.RepetitionPenalty <= math.MaxFloat32) {
		return fmt.Errorf("%w: invalid speech sampling settings", model.ErrInvalidRequest)
	}
	if len(q.Reference) > 0 {
		if len(q.Reference) <= 5*SampleRate {
			return fmt.Errorf("%w: reference audio must be longer than five seconds", model.ErrInvalidRequest)
		}
		q.Reference = q.Reference[:min(len(q.Reference), 15*SampleRate)]
		lo, hi := q.Reference[0], q.Reference[0]
		for _, v := range q.Reference {
			lo, hi = min(lo, v), max(hi, v)
		}
		if !(lo < hi && lo >= -math.MaxFloat32 && hi <= math.MaxFloat32) {
			return fmt.Errorf("%w: silent or non-finite reference audio", model.ErrInvalidRequest)
		}
	}
	return nil
}

type run struct {
	windows, snake []float32
	*Model
	audio.Run
	rng *rand.Rand
}

func (m *Model) Generate(ctx context.Context, req Request) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limited := req.MaxTokens != 0
	if err := req.validate(); err != nil {
		return nil, err
	}
	ids := m.bpe.EncodeAdded(normalize(req.Input))
	if len(ids) > MaxTextTokens {
		return nil, fmt.Errorf("%w: speech input is %d tokens, maximum %d", model.ErrInvalidRequest, len(ids), MaxTextTokens)
	}
	r := &run{Model: m, Run: m.Start(ctx), rng: rand.New(rand.NewPCG(req.Seed, req.Seed+1))}
	defer r.Finish()
	v := m.builtin
	if len(req.Reference) > 0 {
		v = r.reference(req.Reference)
		if r.Err != nil {
			return nil, r.Err
		}
	}
	var wav []float32
	for _, text := range m.passages(ids) {
		tokens, err := r.predict(v, text, req)
		if err != nil {
			return nil, err
		}
		mel := r.mel(v, append(tokens, silence, silence, silence))
		if !r.OK() {
			return nil, r.Err
		}
		part := r.vocode(mel)
		if m.HasWatermark() && r.OK() {
			part = r.watermark(part)
		}
		if !r.OK() {
			return nil, r.Err
		}
		if wav == nil {
			wav = part
		} else {
			wav = append(wav, part...)
		}
		if limited {
			req.MaxTokens -= len(tokens)
			if req.MaxTokens == 0 {
				break
			}
		}
	}
	return wav, ctx.Err()
}

func (m *Model) passages(ids []int) [][]int {
	var out [][]int
	for len(ids) > 0 {
		n := passageEnd(ids, m.bpe.Piece)
		if n == len(ids) && len(out) == 0 {
			return [][]int{ids}
		}
		// Normalize each passage independently, including the leading
		// space carried by the first GPT-2 token after a split.
		var s strings.Builder
		for _, id := range ids[:n] {
			s.WriteString(m.bpe.Piece(id))
		}
		out = append(out, m.bpe.EncodeAdded(normalize(s.String())))
		ids = ids[n:]
	}
	return out
}

// T3 can stop early or insert long pauses when asked to speak an entire
// paragraph. Prefer complete sentences of up to about 20 seconds. For a
// single long sentence, fall back to a clause or word boundary. Split only
// before a space so multi-byte characters and added voice tags stay intact.
func passageEnd(ids []int, piece func(int) string) int {
	const target = 72
	if len(ids) <= target {
		return len(ids)
	}
	var sentence, clause, word int
	for i := 1; i <= target; i++ {
		if !strings.HasPrefix(piece(ids[i]), " ") {
			continue
		}
		s := strings.TrimRight(piece(ids[i-1]), "\"')]")
		if len(s) == 0 {
			continue
		}
		last := s[len(s)-1]
		if last == '.' || last == '?' || last == '!' {
			sentence = i
		}
		// Avoid leaving only a handful of words after a mid-sentence cut.
		if i <= len(ids)-target/4 {
			word = i
			if last == ',' || last == ';' {
				clause = i
			}
		}
	}
	for _, n := range []int{sentence, clause, word} {
		if n > 0 {
			return n
		}
	}
	return len(ids)
}
