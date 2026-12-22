package tokenizer

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// GPT-2 groups consecutive digits and recognizes only lowercase contractions.
var gpt2Split = withSpaces(regexp.MustCompile(`^(?:'s|'t|'re|'ve|'m|'ll|'d| ?\pL+| ?\pN+| ?[^` + space + `\pL\pN]+)`))

// LoadWhisper reads a multilingual tokenizer.json with GPT-2 splitting.
func LoadWhisper(file string, size int) (*BPE, error) { return load(file, size, whisperBPE) }

// LoadGPT2 reads the original, separate ByteLevel vocabulary and merge files.
func LoadGPT2(dir string, size int) (*BPE, error) {
	read := func(name string) (map[string]int, error) {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		var v map[string]int
		err = json.Unmarshal(raw, &v)
		return v, err
	}
	vocab, err := read("vocab.json")
	if err != nil {
		return nil, err
	}
	added, err := read("added_tokens.json")
	if err != nil {
		return nil, err
	}
	if len(vocab)+len(added) != size || added == nil {
		return nil, fmt.Errorf("expected %d tokens, got %d", size, len(vocab)+len(added))
	}
	b := &BPE{Split: gpt2Split, pieces: make([]string, size), rules: make(map[pair]merge, len(vocab)), Added: added}
	if err := b.byteVocabulary(vocab); err != nil {
		return nil, err
	}
	for token, id := range added {
		if token == "" || id < len(vocab) || id >= size || b.pieces[id] != "" {
			return nil, fmt.Errorf("invalid added token %d", id)
		}
		b.pieces[id] = token
	}
	if id, ok := vocab["<|endoftext|>"]; ok {
		b.Added["<|endoftext|>"] = id
	}
	f, err := os.Open(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		line := s.Text()
		if strings.HasPrefix(line, "#version:") || line == "" {
			continue
		}
		left, right, ok := strings.Cut(line, " ")
		if !ok {
			return nil, fmt.Errorf("invalid GPT-2 merge %q", line)
		}
		if err := b.addMerge(vocab, left, right, len(b.rules)); err != nil {
			return nil, err
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	if len(b.rules)+256+1 != len(vocab) {
		return nil, fmt.Errorf("incomplete GPT-2 merge table (%d merges)", len(b.rules))
	}
	return b, nil
}

// EncodeAdded splits added tokens before applying the ordinary pre-tokenizer.
// Whitespace on either side of a tag remains part of the surrounding text.
func (b *BPE) EncodeAdded(s string) []int {
	var ids []int
	start := 0
	for i := 0; i < len(s); i++ {
		match := ""
		for token := range b.Added {
			if len(token) > len(match) && strings.HasPrefix(s[i:], token) {
				match = token
			}
		}
		if match != "" {
			ids = append(ids, b.Encode(s[start:i])...)
			ids = append(ids, b.Added[match])
			start = i + len(match)
			i = start - 1
		}
	}
	return append(ids, b.Encode(s[start:])...)
}
