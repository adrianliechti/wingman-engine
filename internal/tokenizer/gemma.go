package tokenizer

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// LoadGemma loads a SentencePiece-style BPE with a space replacement and
// explicit <0xXX> fallback tokens. vocabSize includes any extra marker rows.
func LoadGemma(file string, vocabSize int) (*BPE, error) {
	return load(file, vocabSize, gemmaBPE)
}

func (b *BPE) gemmaVocabulary(vocab map[string]int) error {
	b.chars = make(map[rune]int)
	for s, id := range vocab {
		if id < 0 || id >= len(b.pieces) || b.pieces[id] != "" || s == "" {
			return fmt.Errorf("invalid Gemma token id %d", id)
		}
		if r, n := utf8.DecodeRuneInString(s); n == len(s) {
			b.chars[r] = id
		}
		b.pieces[id] = strings.ReplaceAll(s, "▁", " ")
	}
	for i := range b.bytes {
		id, ok := vocab[fmt.Sprintf("<0x%02X>", i)]
		if !ok {
			return fmt.Errorf("missing Gemma fallback byte %02x", i)
		}
		b.bytes[i] = id
		b.pieces[id] = string([]byte{byte(i)})
	}
	return nil
}

func (b *BPE) encodeGemma(s string) []int {
	list := make([]node, 0, len(s))
	push := func(id int) {
		i := len(list)
		list = append(list, node{id, i - 1, i + 1})
	}
	for s != "" {
		r, n := utf8.DecodeRuneInString(s)
		if r == ' ' {
			r = '▁'
		}
		if id, ok := b.chars[r]; ok {
			push(id)
		} else {
			for i := range n {
				push(b.bytes[s[i]])
			}
		}
		s = s[n:]
	}
	return b.merge(nil, list)
}
