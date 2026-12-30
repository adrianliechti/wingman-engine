package tokenizer

import (
	"slices"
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

func TestEncodeAdded(t *testing.T) {
	b := &BPE{Added: map[string]int{"<s>": 256, "</s>": 257, "<s>x": 258}, Split: TekkenSplit}
	for i := range 256 {
		b.bytes[i] = i
	}
	ids := b.EncodeAdded("A<s>x </s>B<s>")
	if !slices.Equal(ids, []int{65, 258, 32, 257, 66, 256}) {
		t.Fatal(ids)
	}
}
