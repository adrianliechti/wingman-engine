package jina

import (
	"fmt"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

const (
	choices     = 255
	levels      = 10
	docMarker   = "<|embed_token|>"
	queryMarker = "<|rerank_token|>"
)

func marker(i int) string {
	switch {
	case i < choices:
		return fmt.Sprintf("<|choice_%d|>", i)
	case i < choices+levels:
		return fmt.Sprintf("<|level_%d|>", i-choices)
	case i == choices+levels:
		return "<|yes|>"
	default:
		return "<|no|>"
	}
}

func (m *Model) checkTokens() error {
	require := []string{"<|im_start|>", "<|im_end|>"}
	switch m.Architecture {
	case Ranking:
		require = append(require, "<think>", "</think>", docMarker, queryMarker)
	case Omni:
		c := m.cfg
		for label, id := range map[string]int{"<|vision_start|>": c.VisionStart, "<|vision_end|>": c.VisionEnd, "<|image_pad|>": c.ImageToken, "<|video_pad|>": c.VideoToken, "<|audio_start|>": c.AudioStart, "<|audio_pad|>": c.AudioToken, "<|audio_end|>": c.AudioEnd} {
			if got, ok := m.tok.Added[label]; !ok || got != id {
				return fmt.Errorf("invalid Omni token %s", label)
			}
		}
	}
	for _, label := range require {
		if _, ok := m.tok.Added[label]; !ok {
			return fmt.Errorf("missing %s token", label)
		}
	}
	return nil
}

// Tokenize a formatted prompt using its checkpoint's added tokens. Only
// recognize complete delimiters and bound the scan for unterminated text.
func (m *Model) formatted(text string) []int { return formatted(m.tok, text) }

func formatted(tok *tokenizer.BPE, text string) []int {
	var ids []int
	start := 0
	for i := 0; i < len(text); i++ {
		if text[i] != '<' {
			continue
		}
		n := strings.IndexByte(text[i:min(i+64, len(text))], '>')
		if n < 0 {
			continue
		}
		end := i + n + 1
		if id, ok := tok.Added[text[i:end]]; ok {
			ids = append(ids, tok.Encode(text[start:i])...)
			ids = append(ids, id)
			start, i = end, end-1
		}
	}
	return append(ids, tok.Encode(text[start:])...)
}
