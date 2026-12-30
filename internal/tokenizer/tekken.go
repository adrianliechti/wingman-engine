package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
)

// LoadTekken builds merge rules from byte ranks. Ordinary text tokens start
// after the reserved control vocabulary. Special strings never become merges.
func LoadTekken(path string, vocab int, split func(string) int) (*BPE, error) {
	return loadTekken(path, vocab, split, "v15", nil)
}

// LoadTekkenV7 reads the active vocabulary prefix and optional audio settings
// from a Voxtral snapshot. The file also carries ranks for larger vocabularies.
func LoadTekkenV7(path string, vocab int, audio any) (*BPE, error) {
	return loadTekken(path, vocab, TekkenSplit, "v7", audio)
}

func loadTekken(path string, vocab int, split func(string) int, version string, audio any) (*BPE, error) {
	var file struct {
		Audio  json.RawMessage
		Config struct {
			Version  string `json:"version"`
			Size     int    `json:"default_vocab_size"`
			Specials int    `json:"default_num_special_tokens"`
		}
		Vocab []struct {
			Rank  int
			Bytes []byte `json:"token_bytes"`
		}
		Special []struct {
			Rank  int
			Token string `json:"token_str"`
		} `json:"special_tokens"`
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if err = json.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	offset := file.Config.Specials
	if file.Config.Version != version || offset != len(file.Special) || offset < 1 || vocab-offset < 256 ||
		len(file.Vocab) < vocab-offset || version == "v15" && len(file.Vocab) != vocab-offset ||
		version == "v7" && file.Config.Size != vocab {
		return nil, fmt.Errorf("unsupported Tekken vocabulary")
	}
	if audio != nil {
		if err := json.Unmarshal(file.Audio, audio); err != nil {
			return nil, fmt.Errorf("invalid Tekken audio settings: %w", err)
		}
	}
	file.Vocab = file.Vocab[:vocab-offset]
	t := &BPE{Split: split, pieces: make([]string, vocab), rules: make(map[pair]merge), Added: map[string]int{}}
	for _, v := range file.Special {
		if _, duplicate := t.Added[v.Token]; duplicate || v.Rank < 0 || v.Rank >= offset || t.pieces[v.Rank] != "" || v.Token == "" {
			return nil, fmt.Errorf("invalid special token %d", v.Rank)
		}
		t.Added[v.Token], t.pieces[v.Rank] = v.Rank, v.Token
	}
	ranks := make(map[string]int, len(file.Vocab))
	for _, v := range file.Vocab {
		s := string(v.Bytes)
		id := v.Rank + offset
		if v.Rank < 0 || id >= vocab || id < offset || len(s) == 0 || ranks[s] != 0 || t.pieces[id] != "" {
			return nil, fmt.Errorf("invalid Tekken token %d", id)
		}
		t.pieces[id] = s
		ranks[s] = id
		if len(s) == 1 {
			t.bytes[s[0]] = id
		}
	}
	for _, id := range t.bytes {
		if id == 0 {
			return nil, fmt.Errorf("incomplete Tekken byte vocabulary")
		}
	}
	for s, id := range ranks {
		for k := 1; k < len(s); k++ {
			a, b := ranks[s[:k]], ranks[s[k:]]
			if a > 0 && b > 0 && a < id && b < id {
				t.rules[pair{a, b}] = merge{id, id}
			}
		}
	}
	return t, nil
}
