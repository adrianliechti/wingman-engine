// Package whisper runs OpenAI Whisper large-v3-turbo on local snapshots.
package whisper

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

const (
	Architecture = "whisper"
	hidden       = 1280
	heads        = 20
	headWidth    = hidden / heads
	encLayers    = 32
	decLayers    = 4
	sourceFrames = 1500
	Context      = 448
	vocab        = 51866
	eot          = 50257
	sot          = 50258
	transcribe   = 50360
	prev         = 50362
	noSpeech     = 50363
	noTimes      = 50364
	timeStart    = noTimes + 1
)

type Model struct {
	audio.Base
	bpe               *tokenizer.BPE
	lang              map[string]int
	suppressed, first []int
	maxInitial        int
	conv1, conv2      audio.Projection
	encPos, decPos    checkpoint.Visual
	tokens            audio.Projection
	encoder           [encLayers]block
	decoder           [decLayers]block
	encNorm, decNorm  audio.LayerNorm
}

type block struct {
	self, cross attention
	norm        audio.LayerNorm
	up, down    audio.Projection
}

type attention struct {
	norm         audio.LayerNorm
	q, k, v, out audio.Projection
}

func bindAttention(b *audio.Binder, name string) attention {
	return attention{
		norm: b.Norm(name+"_layer_norm", hidden),
		q:    b.Linear(name+".q_proj", hidden, hidden),
		k:    b.Matrix(name+".k_proj", hidden, hidden),
		v:    b.Linear(name+".v_proj", hidden, hidden),
		out:  b.Linear(name+".out_proj", hidden, hidden),
	}
}

func bindLayers(b *audio.Binder, stack []block, name string, cross bool) {
	for i := range stack {
		base := fmt.Sprintf("model.%s.layers.%d.", name, i)
		stack[i] = block{
			self: bindAttention(b, base+"self_attn"),
			norm: b.Norm(base+"final_layer_norm", hidden),
			up:   b.Linear(base+"fc1", hidden, 4*hidden),
			down: b.Linear(base+"fc2", 4*hidden, hidden),
		}
		if cross {
			stack[i].cross = bindAttention(b, base+"encoder_attn")
		}
	}
}

func Open(dir string) (*Model, error) {
	m := new(Model)
	if err := m.config(dir); err != nil {
		return nil, err
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	m.SourceBytes, m.Shards, m.Tensors = s.Size, s.Shards, len(s.Tensors)
	// Keep the decoder resident after expanding the large FP16 encoder.
	m.Weights.MaxBytes = 4 << 30
	b := &audio.Binder{Snapshot: s}
	m.conv1 = b.Conv("model.encoder.conv1", audio.MelBins, hidden, 3)
	m.conv2 = b.Conv("model.encoder.conv2", hidden, hidden, 3)
	m.encPos = b.Get("model.encoder.embed_positions.weight", sourceFrames, hidden)
	m.decPos = b.Get("model.decoder.embed_positions.weight", Context, hidden)
	m.tokens = b.Matrix("model.decoder.embed_tokens", hidden, vocab)
	bindLayers(b, m.encoder[:], "encoder", false)
	bindLayers(b, m.decoder[:], "decoder", true)
	m.encNorm = b.Norm("model.encoder.layer_norm", hidden)
	m.decNorm = b.Norm("model.decoder.layer_norm", hidden)
	if b.Err != nil {
		return nil, b.Err
	}
	return m, nil
}

func (m *Model) config(dir string) error {
	read := func(name string, v any) error {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return err
		}
		return json.Unmarshal(raw, v)
	}
	var c struct {
		Type       string `json:"model_type"`
		Width      int    `json:"d_model"`
		EncHeads   int    `json:"encoder_attention_heads"`
		DecHeads   int    `json:"decoder_attention_heads"`
		Encoder    int    `json:"encoder_layers"`
		Decoder    int    `json:"decoder_layers"`
		Activation string `json:"activation_function"`
		Bins       int    `json:"num_mel_bins"`
		Vocab      int    `json:"vocab_size"`
		Source     int    `json:"max_source_positions"`
		Target     int    `json:"max_target_positions"`
	}
	if err := read("config.json", &c); err != nil {
		return err
	}
	if c.Type != Architecture || c.Width != hidden || c.EncHeads != heads || c.DecHeads != heads ||
		c.Encoder != encLayers || c.Decoder != decLayers || c.Activation != "gelu" || c.Bins != audio.MelBins ||
		c.Vocab != vocab || c.Source != sourceFrames || c.Target != Context {
		return fmt.Errorf("expected Whisper large-v3-turbo configuration")
	}
	var f struct {
		Rate    int `json:"sampling_rate"`
		Size    int `json:"feature_size"`
		FFT     int `json:"n_fft"`
		Hop     int `json:"hop_length"`
		Samples int `json:"n_samples"`
	}
	if err := read("preprocessor_config.json", &f); err != nil {
		return err
	}
	if f.Rate != audio.SampleRate || f.Size != audio.MelBins || f.FFT != 400 || f.Hop != 160 || f.Samples != audio.WindowSamples {
		return fmt.Errorf("expected Whisper 16 kHz, 128-bin feature extractor")
	}
	var g struct {
		Lang       map[string]int `json:"lang_to_id"`
		Suppress   []int          `json:"suppress_tokens"`
		First      []int          `json:"begin_suppress_tokens"`
		MaxInitial int            `json:"max_initial_timestamp_index"`
		NoTimes    int            `json:"no_timestamps_token_id"`
	}
	if err := read("generation_config.json", &g); err != nil {
		return err
	}
	if g.NoTimes != noTimes || len(g.Lang) != 100 || g.MaxInitial < 0 || g.MaxInitial > sourceFrames {
		return fmt.Errorf("invalid Whisper generation config")
	}
	for _, ids := range [][]int{g.Suppress, g.First} {
		for _, id := range ids {
			if id < 0 || id >= vocab {
				return fmt.Errorf("invalid suppressed token %d", id)
			}
		}
	}
	m.suppressed, m.first, m.maxInitial = g.Suppress, g.First, g.MaxInitial
	tok, err := tokenizer.LoadWhisper(filepath.Join(dir, "tokenizer.json"), vocab)
	if err != nil {
		return err
	}

	m.bpe = tok
	for id, text := range map[int]string{
		eot: "<|endoftext|>", sot: "<|startoftranscript|>", transcribe: "<|transcribe|>", prev: "<|startofprev|>",
		noSpeech: "<|nospeech|>", noTimes: "<|notimestamps|>", timeStart: "<|0.00|>", vocab - 1: "<|30.00|>",
	} {
		if tok.Piece(id) != text {
			return fmt.Errorf("expected Whisper token %s at %d", text, id)
		}
	}
	m.lang = make(map[string]int, len(g.Lang))
	for token, id := range g.Lang {
		if id <= sot || id >= transcribe-1 || tok.Piece(id) != token || !strings.HasPrefix(token, "<|") || !strings.HasSuffix(token, "|>") || len(token) < 6 {
			return fmt.Errorf("invalid language token %q", token)
		}
		m.lang[token[2:len(token)-2]] = id
	}
	return nil
}

func (m *Model) Close() {
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Model{}
}
