package local

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/pkg/model"
	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
	"github.com/adrianliechti/wingman/pkg/provider"
)

type decoder struct {
	allowed          map[string]map[string]any
	aliases          map[string]provider.Tool
	required, single bool
	calls            int
	thinking, inCall bool
	literal          bool
	pending          string
	payload          strings.Builder
}

func newDecoder(o *provider.CompleteOptions, thinking bool) *decoder {
	d := &decoder{thinking: thinking, allowed: map[string]map[string]any{}, aliases: provider.ToolAliases(o.Tools)}
	if opts := o.ToolOptions; opts != nil {
		d.required = opts.Choice == provider.ToolChoiceAny
		d.single = opts.DisableParallelToolCalls
		if opts.Choice == provider.ToolChoiceNone {
			return d
		}
	}
	for _, t := range provider.FlattenTools(o.Tools) {
		d.allowed[t.Name] = t.Parameters
	}
	return d
}

// Delimiters may straddle tokens or stop-filter boundaries. Hold back
// only their possible prefixes and unvalidated function arguments.
func (d *decoder) push(chunk engine.Chunk) ([]provider.Content, error) {
	if d.literal && chunk.Text != "" {
		return []provider.Content{provider.TextContent(chunk.Text)}, nil
	}
	var content []provider.Content
	d.pending += chunk.Text
scan:
	for len(d.pending) > 0 {
		var tags []string
		switch {
		case d.thinking:
			tags = []string{"<think>", "</think>"}
		case d.inCall:
			tags = []string{"</tool_call>"}
		case len(d.allowed) > 0:
			tags = []string{"<tool_call>"}
		}
		end, match := len(d.pending), ""
		for _, tag := range tags {
			if i := strings.Index(d.pending, tag); i >= 0 && i < end {
				end, match = i, tag
			}
		}
		if match == "" && chunk.Finish == "" && chunk.ToolCall == nil {
			if i := strings.LastIndexByte(d.pending, '<'); i >= 0 {
				for _, tag := range tags {
					if strings.HasPrefix(tag, d.pending[i:]) {
						end = i
						break
					}
				}
			}
		}
		if text := d.pending[:end]; text != "" {
			switch {
			case d.inCall:
				d.payload.WriteString(text)
			case d.thinking:
				content = append(content, provider.ReasoningContent(provider.Reasoning{Content: provider.TextParts(text)}))
			default:
				content = append(content, provider.TextContent(text))
			}
		}
		d.pending = d.pending[end+len(match):]
		switch match {
		case "":
			break scan
		case "</think>":
			d.thinking = false
		case "<tool_call>":
			d.inCall = true
		case "</tool_call>":
			call, err := d.finishCall()
			if err != nil {
				return nil, err
			}
			content = append(content, provider.ToolCallContent(call))
		}
	}
	if chunk.ToolCall != nil {
		if d.inCall || d.thinking {
			return nil, provider.InvalidResponse("unexpected native tool call")
		}
		call, err := d.validate(*chunk.ToolCall)
		if err != nil {
			return nil, err
		}
		content = append(content, provider.ToolCallContent(call))
	}
	// Qwen4 can end the turn immediately after a complete JSON object.
	// Only a model end token can stand in for the closing tag.
	if d.inCall && (chunk.Finish == engine.EndTurn || chunk.Finish == engine.StopSequence) {
		if chunk.Finish != engine.EndTurn || !strings.HasPrefix(strings.TrimSpace(d.payload.String()), "{") {
			return nil, provider.InvalidResponse("incomplete function call")
		}
		call, err := d.finishCall()
		if err != nil {
			return nil, err
		}
		content = append(content, provider.ToolCallContent(call))
	}
	return content, nil
}

func (d *decoder) finishCall() (provider.ToolCall, error) {
	var f engine.ToolCall
	body := d.payload.String()
	if name, params, ok := qwen.ParseToolCall(body); ok {
		args, err := model.TextArguments(params, d.allowed[name])
		if err != nil {
			return provider.ToolCall{}, provider.InvalidResponse("invalid JSON tool parameter")
		}
		f = engine.ToolCall{Name: name, Arguments: args}
	} else if err := json.Unmarshal([]byte(body), &f); err != nil {
		return provider.ToolCall{}, provider.InvalidResponse("malformed or undeclared function call")
	}
	return d.validate(f)
}

func (d *decoder) validate(f engine.ToolCall) (provider.ToolCall, error) {
	if _, ok := d.allowed[f.Name]; !ok {
		return provider.ToolCall{}, provider.InvalidResponse("malformed or undeclared function call")
	}
	args := bytes.TrimSpace(f.Arguments)
	if !f.Valid() {
		return provider.ToolCall{}, provider.InvalidResponse("expected a function arguments object")
	}
	if d.calls > 0 && d.single {
		return provider.ToolCall{}, provider.InvalidResponse("multiple function calls disabled")
	}
	d.calls++
	d.inCall = false
	d.payload.Reset()
	call := provider.ToolCall{ID: "call_" + rand.Text(), Name: f.Name, Arguments: string(args)}
	return provider.UnflattenToolCall(d.aliases, call), nil
}
