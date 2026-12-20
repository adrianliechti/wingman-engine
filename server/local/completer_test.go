package local

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman/pkg/provider"
)

type scripted struct {
	text    []string
	request engine.Request
	finish  engine.Finish
	emitted int
}

func (s *scripted) Generate(ctx context.Context, req engine.Request) iter.Seq2[engine.Chunk, error] {
	s.request = req
	return func(yield func(engine.Chunk, error) bool) {
		for _, p := range s.text {
			if ctx.Err() != nil {
				yield(engine.Chunk{}, ctx.Err())
				return
			}
			s.emitted++
			if !yield(engine.Chunk{Text: p}, nil) {
				return
			}
		}
		yield(engine.Chunk{Finish: s.finish, InputTokens: 123, OutputTokens: 11, CachedTokens: 12}, nil)
	}
}

func play(s *scripted, opts *provider.CompleteOptions) (*provider.Completion, error) {
	c := &Completer{Model: "local", Engine: s}
	var acc provider.CompletionAccumulator
	for item, err := range c.Complete(context.Background(), []provider.Message{provider.UserMessage("hi")}, opts) {
		if err != nil {
			return nil, err
		}
		acc.Add(*item)
	}
	return acc.Result(), nil
}

func TestComplete(t *testing.T) {
	s := &scripted{text: []string{"<thi", "nk>plan", "ning</think>answer"}, finish: engine.MaxTokens}
	opts := &provider.CompleteOptions{Stop: []string{"bye"}, MaxTokens: new(11), ReasoningOptions: &provider.ReasoningOptions{Type: provider.ReasoningTypeAdaptive}}
	got, err := play(s, opts)
	if err != nil {
		t.Fatal(err)
	}
	if got.Text() != "answer" || got.Message.Content[0].Reasoning.Text() != "planning" || got.Status != provider.CompletionStatusIncomplete || got.StopReason != provider.StopReasonMaxTokens {
		t.Fatalf("%+v", got)
	}
	if got.Usage.CacheReadInputTokens != 12 || got.Usage.InputTokens != 123 || got.Usage.OutputTokens != 11 || got.Model != "local" || got.ID == "" {
		t.Fatal(got)
	}
	if !s.request.Thinking || s.request.MaxTokens != 11 || s.request.Stop[0] != "bye" || s.request.Messages[0].Text != "hi" {
		t.Fatal(s.request)
	}
}

func TestModelSamplingAndEffort(t *testing.T) {
	s := &scripted{text: []string{"ok"}, finish: engine.EndTurn}
	c := &Completer{Model: "local", Engine: s, ModelSampling: true}
	for _, kind := range []provider.ReasoningType{provider.ReasoningTypeAdaptive, provider.ReasoningTypeDisabled} {
		opts := &provider.CompleteOptions{ReasoningOptions: &provider.ReasoningOptions{Type: kind, Effort: provider.EffortXHigh}}
		for _, err := range c.Complete(context.Background(), []provider.Message{provider.UserMessage("hi")}, opts) {
			if err != nil {
				t.Fatal(err)
			}
		}
		enabled := kind == provider.ReasoningTypeAdaptive
		if !s.request.ModelSampling || s.request.Thinking != enabled || (s.request.ReasoningEffort == "xhigh") != enabled {
			t.Fatal(s.request)
		}
	}
}

func TestFunction(t *testing.T) {
	s := &scripted{text: []string{"<tool_", "call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Luzern\"}}\n</tool", "_call>"}, finish: engine.EndTurn}
	opts := &provider.CompleteOptions{Tools: []provider.Tool{{Name: "weather"}}, ToolOptions: &provider.ToolOptions{Choice: provider.ToolChoiceAny}}
	got, err := play(s, opts)
	if err != nil {
		t.Fatal(err)
	}
	calls := got.Message.ToolCalls()
	if len(calls) != 1 || calls[0].Name != "weather" || calls[0].ID == "" || calls[0].Arguments != `{"city":"Luzern"}` || got.StopReason != provider.StopReasonToolUse || got.Text() != "" {
		t.Fatalf("%+v %+v", got, calls)
	}
	if len(s.request.Tools) != 1 || s.request.Tools[0].Name != "weather" {
		t.Fatal(s.request)
	}
	for _, text := range []string{"none", "<tool_call>{", `<tool_call>{"name":"hidden","arguments":{}}</tool_call>`, `<tool_call>{"name":"weather","arguments":[]}</tool_call>`} {
		s.text = []string{text}
		if _, err := play(s, opts); err == nil {
			t.Errorf("accepted %s", text)
		}
	}
}

func TestQwenToolCall(t *testing.T) {
	opts := &provider.CompleteOptions{Tools: []provider.Tool{{Name: "read", Parameters: map[string]any{
		"type": "object", "properties": map[string]any{
			"file_path": map[string]any{"type": "string"},
			"limit":     map[string]any{"type": "integer"},
		},
	}}}}
	// The native Qwen4 call returned to Wingman Agent, split at every byte.
	body := "<tool_call>\n<function=read>\n<parameter=file_path>\npaths.go\n</parameter>\n</function>\n</tool_call>"
	bare := "<tool_call>\n" + `{"name":"read","arguments":{"file_path":"paths.go"}}`
	for _, tc := range []struct{ call, want string }{
		{body, `{"file_path":"paths.go"}`},
		{bare, `{"file_path":"paths.go"}`},
		{"<tool_call><function=read><parameter=file_path>123</parameter><parameter=limit>8</parameter></function></tool_call>", `{"file_path":"123","limit":8}`},
	} {
		got, err := play(&scripted{text: strings.Split(tc.call, ""), finish: engine.EndTurn}, opts)
		if err != nil {
			t.Fatal(err)
		}
		calls := got.Message.ToolCalls()
		if len(calls) != 1 || calls[0].Name != "read" || calls[0].Arguments != tc.want || got.StopReason != provider.StopReasonToolUse {
			t.Fatalf("calls %+v finish %v", calls, got.StopReason)
		}
	}
	for _, bad := range []string{
		strings.Replace(body, "=read>", "=other>", 1),
		strings.Replace(body, "=file_path>", "=limit>", 1),
		strings.Replace(body, "</function>", "", 1),
		strings.TrimSuffix(body, "</tool_call>"),
		strings.TrimSuffix(bare, "}"),
		bare + " extra",
		strings.Replace(bare, "read", "other", 1),
		`<tool_call>{"name":"read","arguments":[]}`,
	} {
		if _, err := play(&scripted{text: []string{bad}, finish: engine.EndTurn}, opts); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
	for _, f := range []engine.Finish{engine.MaxTokens, engine.ContextLimit, engine.StopSequence} {
		d := newDecoder(opts, false)
		got, err := d.push(engine.Chunk{Text: bare, Finish: f})
		if len(got) != 0 || d.calls != 0 || (err != nil) != (f == engine.StopSequence) {
			t.Fatalf("%v returned %v, %v", f, got, err)
		}
	}
}

func TestAbortAndInvalidInput(t *testing.T) {
	s := &scripted{text: []string{"hello", "world"}, finish: engine.EndTurn}
	c := &Completer{Model: "local", Engine: s}
	messages := []provider.Message{provider.UserMessage("hello")}
	for range c.Complete(context.Background(), messages, nil) {
		break
	}
	if s.emitted != 1 {
		t.Fatal("producer continued after consumer exit")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, err := range c.Complete(ctx, messages, nil) {
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	}
	messages[0].Content = []provider.Content{provider.FileContent(&provider.File{Name: "x.png"})}
	for _, err := range c.Complete(context.Background(), messages, nil) {
		if provider.KindFromError(err) != provider.ErrorKindInvalidArgument {
			t.Fatal(err)
		}
	}
}

func TestNativeToolCallValidation(t *testing.T) {
	opts := &provider.CompleteOptions{
		Tools:       []provider.Tool{{Name: "read"}},
		ToolOptions: &provider.ToolOptions{DisableParallelToolCalls: true},
	}
	d := newDecoder(opts, false)
	good := engine.Chunk{ToolCall: &engine.ToolCall{Name: "read", Arguments: []byte(`{"file_path":"paths.go"}`)}}
	got, err := d.push(good)
	if err != nil || len(got) != 1 || got[0].ToolCall == nil || got[0].ToolCall.Name != "read" || got[0].ToolCall.Arguments != `{"file_path":"paths.go"}` {
		t.Fatalf("call %+v: %v", got, err)
	}
	if _, err := d.push(good); err == nil {
		t.Fatal("accepted duplicate call with parallel calls disabled")
	}
	for _, bad := range []engine.ToolCall{
		{Name: "exec", Arguments: []byte("{}")},
		{Name: "read", Arguments: []byte("{")},
		{Name: "read", Arguments: []byte("[]")},
	} {
		if _, err := newDecoder(opts, false).push(engine.Chunk{ToolCall: &bad}); err == nil {
			t.Fatal("accepted invalid native call", bad)
		}
	}
	opts.ToolOptions.Choice = provider.ToolChoiceNone
	if _, err := newDecoder(opts, false).push(good); err == nil {
		t.Fatal("accepted call with tools disabled")
	}
}

func TestAgentToolHistory(t *testing.T) {
	opts := &provider.CompleteOptions{Tools: []provider.Tool{{Kind: provider.ToolKindFunction, Name: "read"}, {Kind: provider.ToolKindFunction, Name: "list"}}}
	history := []provider.Message{
		provider.UserMessage("review paths"),
		{Role: provider.MessageRoleAssistant, Content: []provider.Content{
			provider.TextContent("checking"),
			provider.ToolCallContent(provider.ToolCall{ID: "a", Name: "read", Arguments: `{"file_path":"paths.go"}`}),
			provider.ToolCallContent(provider.ToolCall{ID: "b", Name: "list", Arguments: `{}`}),
		}},
		{Role: provider.MessageRoleUser, Content: []provider.Content{
			provider.ToolResultContent(provider.ToolResult{ID: "b", Parts: provider.TextParts("directory")}),
			provider.ToolResultContent(provider.ToolResult{ID: "a", Parts: provider.TextParts("file")}),
			provider.TextContent("finish"),
		}},
	}
	r, err := request(history, opts)
	if err != nil {
		t.Fatal(err)
	}
	m := r.Messages
	if len(m) != 5 || len(r.Tools) != 2 || m[1].Text != "checking" || len(m[1].ToolCalls) != 2 || m[2].Role != "tool" || m[2].Name != "list" || m[3].Name != "read" || m[3].Text != "file" || m[4].Text != "finish" {
		t.Fatalf("unexpected history %+v", r)
	}
}

func TestToolCacheMarkers(t *testing.T) {
	opts := &provider.CompleteOptions{CacheOptions: &provider.CacheOptions{Mode: provider.CacheModeExplicit}}
	history := []provider.Message{
		{Role: provider.MessageRoleAssistant, Content: []provider.Content{
			provider.TextContent("checking"),
			provider.ToolCallContent(provider.ToolCall{ID: "a", Name: "read", Arguments: "{}"}),
			provider.ToolCallContent(provider.ToolCall{ID: "b", Name: "list", Arguments: "{}"}),
			provider.TextContent("done"),
		}},
		{Role: provider.MessageRoleUser, Content: []provider.Content{
			provider.ToolResultContent(provider.ToolResult{ID: "b", Parts: provider.TextParts("directory")}),
			provider.TextContent("finish"),
		}},
	}
	for _, tc := range []struct{ row, part, message, offset, calls int }{
		{0, 0, 1, len("checking"), 2},
		{0, 1, 1, 0, 1},
		{0, 2, 1, 0, 2},
		{0, 3, 2, len("done"), 0},
		{1, 0, 3, 0, 0},
	} {
		p := &history[tc.row].Content[tc.part]
		p.CacheControl = &provider.CacheControl{}
		r, err := request(history, opts)
		p.CacheControl = nil
		if err != nil || r.Cache.ThroughMessage != tc.message || r.Cache.ThroughByte != tc.offset ||
			tc.message > len(r.Messages) || len(r.Messages[tc.message-1].ToolCalls) != tc.calls {
			t.Fatalf("marker %+v: %+v %v", tc, r, err)
		}
	}
}
