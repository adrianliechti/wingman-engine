package gemma

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestTemplate(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Gemma(dir, false, false); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadGemma(filepath.Join(dir, "tokenizer.json"), 384)
	if err != nil {
		t.Fatal(err)
	}
	user := model.Message{Role: "user", Text: "  Hello! "}
	call := model.Message{Role: "assistant", ToolCalls: []model.ToolCall{{Name: "weather", Arguments: json.RawMessage(`{"regions":["east","west"],"city":"Bern","days":1}`)}}}
	response := model.Message{Role: "tool", Text: "Sunny"}
	const start = "<bos><|turn>user\nHello!<turn|>\n<|turn>model\n"
	const toolCall = `<|tool_call>call:weather{city:<|"|>Bern<|"|>,days:1,regions:[<|"|>east<|"|>,<|"|>west<|"|>]}<tool_call|>`
	const result = `<|tool_response>response:weather{value:<|"|>Sunny<|"|>}<tool_response|>`
	for _, tc := range []struct {
		msgs         []model.Message
		tools        []model.Tool
		effort, want string
	}{
		{[]model.Message{user}, nil, "off", start + "<|channel>thought\n<channel|>"},
		{[]model.Message{user}, nil, "high", "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHello!<turn|>\n<|turn>model\n"},
		{[]model.Message{{Role: "developer", Text: "First."}, user, {Role: "assistant", Text: "Hello."},
			{Role: "system", Text: "Second."}, {Role: "developer", Text: "Third."}, {Role: "user", Text: "What?"}}, nil, "off",
			"<bos><|turn>system\nFirst.<turn|>\n<|turn>user\nHello!<turn|>\n<|turn>model\nHello.<turn|>\n" +
				"<|turn>system\nSecond.<turn|>\n<|turn>developer\nThird.<turn|>\n<|turn>user\nWhat?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"},
		{[]model.Message{user, call}, nil, "off", start + toolCall + "<|tool_response>"},
		{[]model.Message{user, call, response}, nil, "off", start + toolCall + result},
		{[]model.Message{user, call, response, {Role: "assistant", Text: "<|channel>thought\nhidden<channel|>Sunny!"}, user}, nil, "off", start + toolCall + result + "Sunny!<turn|>\n<|turn>user\nHello!<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"},
		{[]model.Message{user}, []model.Tool{{Name: "now", Description: "Date", Parameters: map[string]any{"type": "object", "properties": map[string]any{}}}}, "high",
			"<bos><|turn>system\n<|think|>\n" + `<|tool>declaration:now{description:<|"|>Date<|"|>,parameters:{type:<|"|>OBJECT<|"|>}}<tool|>` + "<turn|>\n<|turn>user\nHello!<turn|>\n<|turn>model\n"},
	} {
		ids, err := ChatWithTools(tok, tc.msgs, tc.tools, tc.effort, true)
		if err != nil {
			t.Fatal(err)
		}
		var b strings.Builder
		for _, id := range ids {
			b.WriteString(tok.Piece(id))
		}
		if got := b.String(); got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

// Rendered by the Gemma 4 instruction tokenizer's apply_chat_template.
func TestToolSchema(t *testing.T) {
	var tool model.Tool
	if err := json.Unmarshal([]byte(`{
		"name":"route","description":"Route","parameters":{"type":"object","properties":{
			"Zone":{"type":"string","enum":["Europe","America"]},
			"city":{"type":"string"},
			"waypoints":{"type":"array","items":{"type":["integer","null"],"minimum":0}},
			"arrivals":{"type":"array","items":{"type":"object","properties":{
				"Time":{"type":"integer"},"day":{"type":"string"}},"required":["day"]}}
		},"required":["city"]}}`), &tool); err != nil {
		t.Fatal(err)
	}
	const want = `declaration:route{description:<|"|>Route<|"|>,parameters:{properties:{` +
		`arrivals:{items:{properties:{day:{type:<|"|>STRING<|"|>},Time:{type:<|"|>INTEGER<|"|>}},required:[<|"|>day<|"|>],type:<|"|>OBJECT<|"|>},type:<|"|>ARRAY<|"|>},` +
		`city:{type:<|"|>STRING<|"|>},waypoints:{items:{minimum:0,type:[<|"|>INTEGER<|"|>,<|"|>NULL<|"|>]},type:<|"|>ARRAY<|"|>},` +
		`Zone:{enum:[<|"|>Europe<|"|>,<|"|>America<|"|>],type:<|"|>STRING<|"|>}},required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}`
	if got, err := declaration(tool); err != nil || got != want {
		t.Fatalf("got %s (%v), want %s", got, err, want)
	}
}

func TestToolRecipient(t *testing.T) {
	r := Recipient{Tools: true}
	var words strings.Builder
	var calls []model.ToolCall
	for _, piece := range []string{
		"<|channel>", "thought\n", "private", "<channel|>", "visible",
		"<|tool_call>", "call:", "search", "{", "value:", quote, "{a:b},\n\"quote\"", quote, ",nested:[{id:23,ok:true},null]}", "<tool_call|>",
		"<|tool_call>", "call:now{}", "<tool_call|>", "<|tool_response>",
	} {
		show, call, err := r.Push(piece)
		if err != nil {
			t.Fatal(err)
		}
		if show {
			words.WriteString(piece)
		}
		if call != nil {
			calls = append(calls, *call)
		}
	}
	if words.String() != "visible" || len(calls) != 2 || calls[0].Name != "search" || calls[1].Name != "now" {
		t.Fatal(words.String(), calls)
	}
	var args map[string]any
	if err := json.Unmarshal(calls[0].Arguments, &args); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(args, map[string]any{"value": "{a:b},\n\"quote\"", "nested": []any{map[string]any{"id": float64(23), "ok": true}, nil}}) {
		t.Fatal(args)
	}
	for _, bad := range []string{"", "call:{a:true}", "call:fn{a:bad}", "call:fn{x:1}{}", "call:fn{x:" + quote + "open}"} {
		if _, err := parseCall(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}
