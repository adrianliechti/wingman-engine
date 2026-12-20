package mistral

import (
	"strings"
	"testing"
)

func TestTekkenToolCalls(t *testing.T) {
	r := &Recipient{Tools: true}
	var text strings.Builder
	var calls []string
	for _, piece := range []string{"[THINK]", "[TOOL_CALLS]", "hidden", "[/THINK]", "Reading", "[TOOL_CALLS]", "re", "ad", "[ARGS]", `{"file_path":`, `"paths.go"}`, "[TOOL_CALLS]", "list", "[ARGS]", "{}", "</s>"} {
		visible, call, err := r.Push(piece)
		if err != nil {
			t.Fatal(err)
		}
		if visible {
			text.WriteString(piece)
		}
		if call != nil {
			calls = append(calls, call.Name+string(call.Arguments))
		}
	}
	if text.String() != "Reading" || strings.Join(calls, " ") != `read{"file_path":"paths.go"} list{}` {
		t.Fatal(text.String(), calls)
	}
}

func TestTekkenRejectsIncompleteCalls(t *testing.T) {
	for _, body := range []string{"", "[]", "{", "{} trailing"} {
		r := Recipient{Tools: true}
		for _, piece := range []string{"[TOOL_CALLS]", "read", "[ARGS]", body, "</s>"} {
			visible, call, err := r.Push(piece)
			if visible || call != nil || (err != nil) != (piece == "</s>") {
				t.Fatalf("%q: %v %+v %v", piece, visible, call, err)
			}
		}
	}
}

func TestTekkenInterruptedCall(t *testing.T) {
	r := Recipient{Tools: true}
	for _, p := range []string{"[TOOL_CALLS]", "read", "[ARGS]", "{"} {
		if _, _, err := r.Push(p); err != nil {
			t.Fatal(err)
		}
	}
	if _, call, err := r.Push("[THINK]"); err == nil || call != nil {
		t.Fatal("accepted reasoning inside invocation")
	}
}
