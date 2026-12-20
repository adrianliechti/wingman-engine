package inkling

import (
	"strings"
	"testing"
)

func TestRecipient(t *testing.T) {
	var r Recipient
	var s strings.Builder
	for _, p := range []string{assistant, thinking, "private", end, tool, text, "output", end, assistant, text, "Par", "is", end, eos} {
		if r.Visible(p) {
			s.WriteString(p)
		}
	}
	if s.String() != "Paris" {
		t.Fatalf("visible %q", s.String())
	}
}

func TestInvocation(t *testing.T) {
	body := `{"name":"read","args":{"file_path":"paths.go"}}`
	r := Recipient{Tools: true}
	var calls int
	for _, piece := range []string{assistant, thinking, invoke, body, end, assistant, "re", "ad", invoke, body[:21], body[21:], end, eos} {
		visible, call, err := r.Push(piece)
		if visible || err != nil {
			t.Fatal(piece, visible, err)
		}
		if call != nil {
			calls++
			if piece != end || call.Name != "read" || string(call.Arguments) != `{"file_path":"paths.go"}` {
				t.Fatal(call)
			}
		}
	}
	if calls != 1 {
		t.Fatalf("got %d calls", calls)
	}
	for _, bad := range []string{body[:21], strings.Replace(body, "read", "other", 1), `{"name":"read","args":3}`} {
		r := Recipient{Tools: true}
		for _, piece := range []string{assistant, "read", invoke, bad, end} {
			visible, call, err := r.Push(piece)
			if visible || call != nil || (err != nil) != (piece == end) {
				t.Fatal(piece, call, err)
			}
		}
	}
}
