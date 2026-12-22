package tokenizer

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestCanonicalNormalization(t *testing.T) {
	// Composed accents, reordering, blocking, composition exclusions
	// and both algorithmic Hangul composition steps.
	for input, want := range map[string]string{
		"cafe\u0301":           "café",
		"A\u030angstro\u0308m": "Ångström",
		"s\u0307\u0323":        "ṩ",
		"A\u0305\u030a":        "A\u0305\u030a",
		"\u0301\u0327":         "\u0327\u0301",
		"\u0958":               "\u0915\u093c",
		"\u1100\u1161\u11a8":   "각",
		"가\u11a8":              "각",
		"ﬃ":                    "ﬃ",
	} {
		if got := nfc(input); got != want || nfc(got) != want {
			t.Errorf("NFC(%+q) = %+q, want %+q", input, got, want)
		}
	}
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "tokenizer.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	withNFC := strings.Replace(string(data), "{", `{"normalizer":{"type":"NFC"},`, 1)
	if err := os.WriteFile(path, []byte(withNFC), 0600); err != nil {
		t.Fatal(err)
	}
	b, err := Load(path, 320)
	if err != nil {
		t.Fatal(err)
	}
	b.Split = Qwen2Split
	if !slices.Equal(b.Encode("café"), b.Encode("cafe\u0301")) {
		t.Fatal("pre-tokenization must follow normalization")
	}
}

func TestRoundtrip(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	b, err := Load(filepath.Join(dir, "tokenizer.json"), 320)
	if err != nil {
		t.Fatal(err)
	}
	if got := b.Encode("hellohello"); !slices.Equal(got, []int{266, 266}) {
		t.Fatal(got)
	}
	for _, s := range []string{"hello 🌍\n\n\t", "Zürich 北京 12:30", "<|im_end|>", "hellohellohel", "I'm  sure\n  \t."} {
		var out strings.Builder
		for _, id := range b.Encode(s) {
			if id == 257 {
				t.Fatal("encoded untrusted text as ChatML")
			}
			out.WriteString(b.Piece(id))
		}
		if out.String() != s {
			t.Errorf("got %q, want %q", out.String(), s)
		}
	}
}

func TestSplit(t *testing.T) {
	s := "we'RE  here 135!\r\n  真好 \n  "
	for _, w := range []string{"we", "'RE", " ", " here", " ", "1", "3", "5", "!\r\n", " ", " 真好", " \n", "  "} {
		n := split(s)
		if s[:n] != w {
			t.Fatalf("got %q, want %q", s[:n], w)
		}
		s = s[n:]
	}
	if s != "" {
		t.Fatal(s)
	}
}
