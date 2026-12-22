package tokenizer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestGPT2Split(t *testing.T) {
	for input, want := range map[string][]string{
		"Don't 12345, ok?":    {"Don", "'t", " 12345", ",", " ok", "?"},
		" I'LL  be\n  there.": {" I", "'", "LL", " ", " be", "\n ", " there", "."},
		"Zürich 你好!  🙂  ":     {"Zürich", " 你好", "!", " ", " 🙂", "  "},
	} {
		var got []string
		for s := input; s != ""; {
			n := gpt2Split(s)
			got = append(got, s[:n])
			s = s[n:]
		}
		if !slices.Equal(got, want) {
			t.Errorf("split %q: %q, want %q", input, got, want)
		}
	}
}

func TestGPT2Files(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, v any) {
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	vocab := map[string]int{"hi": 256, "<|endoftext|>": 257}
	extra := rune(256)
	for i := range 256 {
		ch := rune(i)
		if i < 33 || i > 126 && i < 161 || i == 173 {
			ch = extra
			extra++
		}
		vocab[string(ch)] = i
	}
	write("vocab.json", vocab)
	write("added_tokens.json", map[string]int{"[clear throat]": 258, "[chuckle]": 259})
	merges := filepath.Join(dir, "merges.txt")
	if err := os.WriteFile(merges, []byte("#version: 0.2\nh i\n"), 0600); err != nil {
		t.Fatal(err)
	}
	b, err := LoadGPT2(dir, 260)
	if err != nil {
		t.Fatal(err)
	}
	input := "hi [chuckle], [clear throat]  hi"
	ids := b.EncodeAdded(input)
	if !slices.Equal(ids, []int{256, 32, 259, 44, 32, 258, 32, 32, 256}) {
		t.Fatal(ids)
	}
	var text strings.Builder
	for _, id := range ids {
		text.WriteString(b.Piece(id))
	}
	if text.String() != input || slices.Contains(b.Encode(input), 259) {
		t.Fatal("failed to distinguish ordinary and added tokens")
	}
	write("added_tokens.json", map[string]int{"[bad]": -1, "[chuckle]": 259})
	if _, err := LoadGPT2(dir, 260); err == nil {
		t.Fatal("invalid token ID accepted")
	}
}
