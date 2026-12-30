package voxtral

import (
	"archive/zip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

const (
	SampleRate      = 24000
	DefaultVoice    = "casual_male"
	SpeechContext   = 4096
	MaxSpeechTokens = 2048
	acousticCodes   = 36
	acousticLevels  = 21
	flowSteps       = 7
	// Each codebook reserves zero for empty audio and one for end of audio.
	specialCodes = 2
)

type mistralConfig struct {
	Dim     int     `json:"dim"`
	MLP     int     `json:"hidden_dim"`
	Heads   int     `json:"n_heads"`
	KVHeads int     `json:"n_kv_heads"`
	HeadDim int     `json:"head_dim"`
	Layers  int     `json:"n_layers"`
	Theta   float64 `json:"rope_theta"`
	Epsilon float32 `json:"norm_eps"`
	Bias    bool    `json:"use_biases"`
}

func (c mistralConfig) config(kind string) graph.Config {
	return graph.Config{Type: kind, Hidden: c.Dim, Intermediate: c.MLP, Heads: c.Heads, KVHeads: c.KVHeads, Dim: c.HeadDim, Layers: c.Layers, Epsilon: c.Epsilon, Theta: c.Theta}
}

type ttsConfig struct {
	mistralConfig
	Type       string `json:"model_type"`
	Vocab      int    `json:"vocab_size"`
	Causal     bool   `json:"causal"`
	Limit      int    `json:"max_seq_len"`
	Multimodal struct {
		BOS   int `json:"bos_token_id"`
		Model struct {
			Semantic int    `json:"semantic_codebook_size"`
			Levels   int    `json:"acoustic_codebook_size"`
			Codes    int    `json:"n_acoustic_codebook"`
			Audio    int    `json:"audio_token_id"`
			Begin    int    `json:"begin_audio_token_id"`
			Combine  string `json:"input_embedding_concat_type"`
			Encoding struct {
				Pattern   string  `json:"codebook_pattern"`
				Codebooks int     `json:"num_codebooks"`
				Rate      int     `json:"sampling_rate"`
				FPS       float64 `json:"frame_rate"`
			} `json:"audio_encoding_args"`
			Flow struct {
				mistralConfig
				Input int `json:"input_dim"`
				Steps int `json:"n_decoding_steps"`
			} `json:"acoustic_transformer_args"`
		} `json:"audio_model_args"`
		Codec codecConfig `json:"audio_tokenizer_args"`
	} `json:"multimodal"`
}

type Synthesizer struct {
	audio.Base
	Voices                                     []string
	voiceRows                                  map[string]int
	dir                                        string
	tok                                        *tokenizer.BPE
	text, flow                                 transformer
	embeddings, feedback                       checkpoint.Tensor
	semanticSize                               int
	semantic, condition, time, input, velocity audio.Projection
	times                                      []float32
	codec                                      codec
}

func pad128(n int) int { return (n + 127) / 128 * 128 }

func OpenTTS(dir string) (*Synthesizer, error) {
	var c ttsConfig
	if err := readConfig(dir, "params.json", &c); err != nil {
		return nil, err
	}
	a, codec := c.Multimodal.Model, c.Multimodal.Codec
	text, flow := c.config(TTS), a.Flow.config(acoustic)
	text.MaxLen, text.PromptBatch, text.Vocab = SpeechContext, 256, c.Vocab
	// The acoustic transformer processes the conditional and unconditional
	// branches as two three-row sequences, with no rotary embedding or KV.
	flow.MaxLen, flow.PromptBatch = 6, 6
	if flow.Epsilon == 0 {
		flow.Epsilon = 1e-5
	}
	if c.Type != TTS || !c.Causal || c.Bias || c.Limit < SpeechContext || c.Vocab < 512 || c.Vocab > 1<<20 || !validTransformer(text) ||
		!validTransformer(flow) || a.Flow.Bias || a.Flow.Input != text.Hidden || a.Flow.Dim != text.Hidden ||
		a.Flow.Steps != 0 && a.Flow.Steps != flowSteps || c.Multimodal.BOS != 1 || a.Audio != 24 || a.Begin != 25 || a.Combine != "sum" ||
		a.Encoding.Rate != SampleRate || a.Encoding.FPS != 12.5 || a.Encoding.Pattern != "parallel" || a.Encoding.Codebooks != acousticCodes+1 ||
		a.Codes != acousticCodes || a.Levels != acousticLevels || a.Semantic != codec.Semantic || !codec.valid() {
		return nil, fmt.Errorf("unsupported Voxtral TTS configuration")
	}
	var settings struct {
		Rate   int            `json:"sampling_rate"`
		FPS    float64        `json:"frame_rate"`
		Voices map[string]int `json:"voice_num_audio_tokens"`
	}
	tok, err := tokenizer.LoadTekkenV7(filepath.Join(dir, "tekken.json"), text.Vocab, &settings)
	if err != nil {
		return nil, err
	}
	if tok.Added["<s>"] != 1 || tok.Added["[AUDIO]"] != 24 || tok.Added["[BEGIN_AUDIO]"] != 25 || tok.Added["[NEXT_AUDIO_TEXT]"] != 36 || tok.Added["[REPEAT_AUDIO_TEXT]"] != 35 || settings.Rate != SampleRate || settings.FPS != 12.5 {
		return nil, fmt.Errorf("unsupported Voxtral TTS tokenizer")
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	b := &audio.Binder{Snapshot: s}
	m := &Synthesizer{dir: dir, tok: tok, voiceRows: settings.Voices, semanticSize: a.Semantic}
	m.SourceBytes, m.Shards, m.Tensors = s.Size, s.Shards, len(s.Tensors)
	h := text.Hidden
	m.embeddings, _ = b.Get("mm_audio_embeddings.tok_embeddings.weight", text.Vocab, h).FloatTensor()
	count := a.Semantic + specialCodes + acousticCodes*(acousticLevels+specialCodes)
	m.feedback, _ = b.Get("mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight", pad128(count), h).FloatTensor()
	m.text, m.flow = plan(b, text, 0), plan(b, flow, 0)
	const prefix = "acoustic_transformer."
	m.semantic = b.Matrix(prefix+"semantic_codebook_output", h, pad128(a.Semantic+specialCodes))
	m.condition = b.Matrix(prefix+"llm_projection", h, h)
	m.time = b.Matrix(prefix+"time_projection", h, h)
	m.input = b.Matrix(prefix+"input_projection", acousticCodes, h)
	m.velocity = b.Matrix(prefix+"acoustic_codebook_output", h, acousticCodes)
	m.codec = bindCodec(b, codec)
	if b.Err != nil {
		return nil, b.Err
	}
	for name := range codec.Voices {
		n := settings.Voices[name]
		if n < 1 || n > 1024 || !validVoiceName(name) {
			return nil, fmt.Errorf("invalid Voxtral voice %q", name)
		}
		if _, err := m.voice(name, false); err != nil {
			return nil, err
		}
		m.Voices = append(m.Voices, name)
	}
	if !slices.Contains(m.Voices, DefaultVoice) {
		return nil, fmt.Errorf("missing default Voxtral voice %q", DefaultVoice)
	}
	slices.Sort(m.Voices)
	return m, nil
}

func validVoiceName(name string) bool {
	if len(name) == 0 || len(name) > 64 {
		return false
	}
	for _, c := range name {
		if c != '_' && (c < 'a' || c > 'z') {
			return false
		}
	}
	return true
}

// The supplied .pt files each contain one contiguous BF16 storage. Read
// exactly that entry with the dimensions from Tekken. No pickle execution.
func (m *Synthesizer) voice(name string, load bool) ([]float32, error) {
	n := m.voiceRows[name] * m.text.input.width
	z, err := zip.OpenReader(filepath.Join(m.dir, "voice_embedding", name+".pt"))
	if err != nil {
		return nil, err
	}
	defer z.Close()
	var storage *zip.File
	for _, f := range z.File {
		if f.Name == "voice_embed/data/0" {
			if storage != nil {
				return nil, fmt.Errorf("duplicate voice storage for %s", name)
			}
			storage = f
		}
	}
	if storage == nil || storage.UncompressedSize64 != uint64(n*2) {
		return nil, fmt.Errorf("invalid embedding size for voice %s", name)
	}
	if !load {
		return nil, nil
	}
	f, err := storage.Open()
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, int64(n)*2+1))
	if err != nil {
		return nil, err
	}
	if len(raw) != 2*n {
		return nil, fmt.Errorf("invalid voice %s", name)
	}
	x := make([]float32, n)
	for i := range x {
		v := math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
		if !(v >= -math.MaxFloat32 && v <= math.MaxFloat32) {
			return nil, fmt.Errorf("non-finite voice embedding for %s", name)
		}
		x[i] = v
	}
	return x, nil
}

func (m *Synthesizer) Bind(bind Bind) (err error) {
	if m.text.run, err = bind(m.text.plan); err == nil {
		m.flow.run, err = bind(m.flow.plan)
	}
	return err
}

func (m *Synthesizer) Close() {
	m.text.close()
	m.flow.close()
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Synthesizer{}
}
