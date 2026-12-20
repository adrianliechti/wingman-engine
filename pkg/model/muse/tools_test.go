package muse

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestToolRecipient(t *testing.T) {
	tool := model.Tool{Name: "edit", Parameters: map[string]any{"properties": map[string]any{
		"count": map[string]any{"type": "integer"},
	}}}
	const code = " if i < 7 && n > i {\n\treturn \"hello\"\n}\n"
	args, err := json.Marshal(map[string]any{"count": 3, "code": code, "line": "007"})
	if err != nil {
		t.Fatal(err)
	}
	body, err := renderCall(model.ToolCall{Name: "edit", Arguments: args})
	if err != nil {
		t.Fatal(err)
	}
	r := NewRecipient(false, tool)
	var calls int
	for _, piece := range []string{" to=self", "<|message|>", body, "<|eom|>", "<|start|>", "assistant", " to=ed", "it", "<|message|>", body[:17], body[17:], "<|eot|>"} {
		visible, call, err := r.Push(piece)
		if visible || err != nil {
			t.Fatal(piece, visible, err)
		}
		if call != nil {
			calls++
			if piece != "<|eot|>" || call.Name != "edit" || string(call.Arguments) != string(args) {
				t.Fatalf("got %s %s", call.Name, call.Arguments)
			}
		}
	}
	if calls != 1 {
		t.Fatalf("got %d calls", calls)
	}
	for _, bad := range []string{body[:len(body)-1], body + " extra", body + body, strings.Replace(body, "edit", "nope", 1), strings.Replace(body, "line", "code", 1), strings.Replace(body, ">3<", ">not-a-number<", 1)} {
		if _, err := parseCall(bad, "edit", []model.Tool{tool}); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
	if _, err := parseCall(body, "read", []model.Tool{tool}); err == nil {
		t.Fatal("accepted mismatched recipient")
	}
}

func TestInterruptedToolRecipient(t *testing.T) {
	for _, interrupt := range []string{"<|message|>", "<|start|>"} {
		r := NewRecipient(false, model.Tool{Name: "read"})
		for _, p := range []string{" to=read", "<|message|>", "<atem:function_calls>"} {
			if _, _, err := r.Push(p); err != nil {
				t.Fatal(err)
			}
		}
		if _, call, err := r.Push(interrupt); err == nil || call != nil {
			t.Fatalf("accepted %q inside invocation", interrupt)
		}
	}
}
