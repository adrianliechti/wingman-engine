package tokenizer

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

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
