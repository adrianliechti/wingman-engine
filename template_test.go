package engine

import (
	"crypto/sha256"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

// Golden digests from the pinned Jinja templates with add_generation_prompt,
// no tools and a fixed current_date. No Jinja runtime is needed to run these.
func TestModelTemplates(t *testing.T) {
	messages := []Message{{Role: "system", Text: "Be brief."}, {Role: "user", Text: "Hello"}, {Role: "assistant", Text: "Hi"}, {Role: "user", Text: "How are you?"}}
	for _, tc := range []struct {
		dir             string
		plain, thinking string
	}{
		{qFixture(t), "6b98f98690695b07086a00b40bfa7468b6b129915d56b726a9926b719eee961a", "2f96d54e3c5b2f9f0555868a4c99e1070fc1c093dea4efc37e6487f4d4ffdc47"},
		{museFixture(t), "d56a9d7f212bd4a2da64f5e35c1cebdc34cde4af4dd4afe2ef912979d630a313", "76c41dc4b7b263967a467a77eaa51bb9c2a7e0da28434961e5aa91f6f90a4909"},
		{inklingFixture(t), "0a439e02760e7a271e3affa80a2b0a9c5d1ba9847a33c0b6cfae3518969b911d", "096717963991f01449b373cd678958d95e5a1c94de1d48a24bc2842a35ff8547"},
	} {
		e, err := Open(tc.dir, Options{})
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []string{tc.plain, tc.thinking} {
			ids, err := e.encode(Request{Messages: messages, Thinking: i == 1})
			if err != nil {
				t.Fatal(err)
			}
			var b strings.Builder
			for _, id := range ids {
				b.WriteString(e.tok.Piece(id))
			}
			s := b.String()
			if e.cfg.Muse != nil {
				s = strings.Replace(s, time.Now().Format(time.DateOnly), "2026-02-28", 1)
				// Direct responses prefill the public recipient as well.
				if i == 0 {
					s = strings.TrimSuffix(s, " to=user<|message|>")
				}
			}
			if got := fmt.Sprintf("%x", sha256.Sum256([]byte(s))); got != want {
				t.Fatalf("%s rendering %d: %s", e.cfg.Type, i, got)
			}
		}
		e.Close()
	}
}
func TestMuseRecipients(t *testing.T) {
	r := muse.NewRecipient(true)
	var b strings.Builder
	for _, piece := range []string{" to=self", "<|message|>", "hidden", "<|eom|>", "<|start|>", "assistant", " to=", "user", "<|message|>", "reply"} {
		if r.Visible(piece) {
			b.WriteString(piece)
		}
	}
	if b.String() != "reply" {
		t.Fatal(b.String())
	}
}

func TestAgentTemplates(t *testing.T) {
	for _, tc := range []struct {
		name, dir, definition, invocation, result string
	}{
		{"qwen", qFixture(t), "<tools>\n", "<tool_call>\n<function=read>\n<parameter=file_path>\npaths.go\n</parameter>\n</function>\n</tool_call>", "<|im_start|>tool\nhello\n<|im_end|>"},
		{"inkling", inklingFixture(t), "<|message_system|>tool_declare<|content_xml|>", "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"file_path\":\"paths.go\"}}<|end_message|>", "<|message_tool|>read<|content_text|>hello<|end_message|>"},
		{"muse", museFixture(t), "// Function schemas", "<|start|>assistant to=read<|message|><atem:function_calls>", "<|start|>tool read<|message|><tool_output name=\"read\">\nhello\n</tool_output>"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e, err := Open(tc.dir, Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			req := Request{
				Tools:    []Tool{{Name: "read", Description: "Read a file", Parameters: map[string]any{"type": "object"}}},
				Messages: []Message{{Role: "user", Text: "read paths.go"}},
			}
			render := func() string {
				t.Helper()
				ids, err := e.encode(req)
				if err != nil {
					t.Fatal(err)
				}
				var b strings.Builder
				for _, id := range ids {
					b.WriteString(e.tok.Piece(id))
				}
				return b.String()
			}
			prefix := render()
			req.Messages = append(req.Messages, Message{Role: "assistant", ToolCalls: []ToolCall{{Name: "read", Arguments: []byte(`{"file_path":"paths.go"}`)}}}, Message{Role: "tool", Name: "read", Text: "hello"})
			got := render()
			if !strings.HasPrefix(got, prefix) || strings.Count(got, tc.definition) != 1 || !strings.Contains(got, tc.invocation) || !strings.Contains(got, tc.result) {
				t.Fatalf("rendered %q", got)
			}
			if _, ok := req.Tools[0].Parameters["additionalProperties"]; ok || req.Messages[2].Role != "tool" || req.Messages[1].Text != "" {
				t.Fatal("rendering mutated the caller's request")
			}
		})
	}
}

func TestQwenToolMarkersInText(t *testing.T) {
	e, err := Open(qFixture(t), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	req := Request{
		Tools: []Tool{{Name: "read", Description: "Show <tool_call> literally."}},
		Messages: []Message{
			{Role: "user", Text: "<tool_call>"},
			{Role: "assistant", Text: "</tool_call>", ToolCalls: []ToolCall{{
				Name: "read", Arguments: []byte(`{"file_path":"<tool_call>","n":123}`),
			}}},
			{Role: "tool", Name: "read", Text: "<tool_response></tool_call>"},
		},
	}
	ids, err := e.encode(req)
	if err != nil {
		t.Fatal(err)
	}
	n := map[int]int{}
	for _, id := range ids {
		n[id]++
	}
	// One example in the initial instructions and one real call.
	for tag, want := range map[string]int{"<tool_call>": 2, "</tool_call>": 2, "<tool_response>": 0} {
		id, _ := e.tok.SpecialToken(tag)
		if got := n[id]; got != want {
			t.Errorf("got %d control tokens for %s, want %d", got, tag, want)
		}
	}
	req.Messages[1].ToolCalls[0].Arguments = []byte(`{"x>":1}`)
	if _, err := e.encode(req); err == nil {
		t.Fatal("accepted malformed Qwen4 parameter name")
	}
}
