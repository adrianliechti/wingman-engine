package engine

import (
	"os"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
)

// A text model owns the distinction between raw completion, chat
// formatting and ordinary text within a media prompt.
type textTokenizer interface {
	Encode(string) []int
	EncodePrompt(string) []int
	Piece(int) string
	SpecialToken(string) (int, bool)
	Render(messages []Message, tools []Tool, effort string, generation bool) ([]int, error)
}

type bpeTokenizer struct {
	*tokenizer.BPE
	bos    int
	render func(*tokenizer.BPE, []Message, []Tool, string, bool) ([]int, error)
}

func (t *bpeTokenizer) SpecialToken(name string) (int, bool) {
	id, ok := t.Added[name]
	return id, ok
}

func (t *bpeTokenizer) EncodePrompt(prompt string) []int {
	ids := t.Encode(prompt)
	if t.bos >= 0 {
		ids = append([]int{t.bos}, ids...)
	}
	return ids
}

func (t *bpeTokenizer) Render(messages []Message, tools []Tool, effort string, generation bool) ([]int, error) {
	return t.render(t.BPE, messages, tools, effort, generation)
}

func (c config) textTokenizer(tok *tokenizer.BPE) textTokenizer {
	t := &bpeTokenizer{BPE: tok, bos: -1, render: qwen.ChatWithTools}
	switch {
	case c.Gemma != nil:
		t.render = gemma.ChatWithTools
		// Only base Gemma checkpoints prepend BOS for raw text.
		if !c.Gemma.Chat {
			t.bos = c.Gemma.BOS
		}
	case c.Ink != nil:
		t.render = inkling.ChatWithTools
	case c.Muse != nil:
		t.render, t.bos = muse.ChatWithTools, c.Muse.BOS
	case c.M5 != nil:
		t.render, t.bos = mistral.ChatWithTools, tok.Added["<s>"]
	}
	return t
}

func (c config) loadTokenizer(dir string) (*tokenizer.BPE, error) {
	var err error
	tokPath := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(tokPath); os.IsNotExist(err) {
		tokPath = filepath.Join(dir, "tokenizer-compat", "tokenizer.json")
	}
	var tok *tokenizer.BPE
	if c.Gemma != nil {
		tok, err = tokenizer.LoadGemma(tokPath, c.Vocab+c.Gemma.Markers)
		if err == nil {
			err = gemma.Configure(tok, c.Gemma.BOS, c.EOS)
		}
		if err == nil && c.Jina == jina.Decision {
			err = jina.CheckMarkers(tok, c.Vocab)
		}
	} else if c.M5 != nil {
		tok, err = mistral.Load(filepath.Join(dir, "tekken.json"), c.Vocab)
	} else {
		tok, err = tokenizer.Load(tokPath, c.Vocab)
	}
	if err != nil {
		return nil, err
	}
	if c.Ink != nil {
		if err = inkling.Configure(tok, c.EOS); err != nil {
			return nil, err
		}
	}
	if c.Muse != nil {
		if err = muse.Configure(tok, c.Muse.BOS, c.EOS); err != nil {
			return nil, err
		}
	}
	return tok, nil
}
