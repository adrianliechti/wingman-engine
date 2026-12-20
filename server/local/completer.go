// Package local adapts an embedded engine to Wingman's completion contract.
package local

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"strings"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman/pkg/provider"
	"github.com/adrianliechti/wingman/pkg/provider/adapter"
	"github.com/adrianliechti/wingman/pkg/provider/tools"
)

type Generator interface {
	Generate(context.Context, engine.Request) iter.Seq2[engine.Chunk, error]
}

type Completer struct {
	Model         string
	Engine        Generator
	ModelSampling bool
}

var _ provider.Completer = (*Completer)(nil)

func (c *Completer) Complete(ctx context.Context, messages []provider.Message, options *provider.CompleteOptions) iter.Seq2[*provider.Completion, error] {
	messages, options = provider.ResolveConfigurationUpdates(provider.ResolveInstructions(messages), options)
	protocol := adapter.Protocol{Tools: tools.Adapter{FunctionErrorsAsText: true}}
	return protocol.Complete(ctx, messages, options, c.complete)
}

func (c *Completer) complete(ctx context.Context, messages []provider.Message, opts *provider.CompleteOptions) iter.Seq2[*provider.Completion, error] {
	return func(yield func(*provider.Completion, error) bool) {
		req, err := request(messages, opts)
		if err != nil {
			yield(nil, provider.InvalidRequest(err))
			return
		}
		req.ModelSampling = c.ModelSampling
		id := "chatcmpl-" + rand.Text()
		thinking := req.Thinking
		if g, ok := c.Engine.(interface{ StreamsThinking() bool }); ok {
			thinking = thinking && g.StreamsThinking()
		}
		decoder := newDecoder(opts, thinking)
		for chunk, err := range c.Engine.Generate(ctx, req) {
			if err != nil {
				if errors.Is(err, engine.ErrInvalidRequest) {
					err = provider.InvalidRequest(err)
				}
				yield(nil, err)
				return
			}
			content, err := decoder.push(chunk)
			if err != nil {
				yield(nil, err)
				return
			}
			delta := &provider.Completion{ID: id, Model: c.Model}
			if len(content) > 0 {
				delta.Message = &provider.Message{Role: provider.MessageRoleAssistant, Content: content}
			}
			if chunk.Finish != "" {
				delta.Usage = &provider.Usage{InputTokens: chunk.InputTokens, OutputTokens: chunk.OutputTokens, CacheReadInputTokens: chunk.CachedTokens, CacheCreationInputTokens: chunk.CacheWriteTokens}
				delta.Status = provider.CompletionStatusCompleted
				delta.StopReason = provider.StopReason(chunk.Finish)
				delta.StopSequence = chunk.Stop
				switch chunk.Finish {
				case engine.ContextLimit, engine.MaxTokens:
					delta.Status = provider.CompletionStatusIncomplete
				default:
					if decoder.calls > 0 {
						delta.StopReason = provider.StopReasonToolUse
					}
					if decoder.required && decoder.calls == 0 {
						yield(nil, provider.InvalidResponse("model did not call a required function"))
						return
					}
				}
				done := delta.StopReason == provider.StopReasonEndTurn || delta.StopReason == provider.StopReasonStopSequence
				delta.EndTurn = &done
			}
			if delta.Message == nil && chunk.Finish == "" {
				continue
			}
			if !yield(delta, nil) {
				return
			}
		}
	}
}

func request(messages []provider.Message, o *provider.CompleteOptions) (engine.Request, error) {
	r := engine.Request{Stop: o.Stop}
	if cache := o.CacheOptions; cache != nil {
		r.Cache.Key = cache.Key
		r.Cache.Explicit = cache.Mode == provider.CacheModeExplicit
		r.Cache.TTL = cacheTTL(cache.Retention)
	}
	defaultTTL := r.Cache.TTL
	if o.MaxTokens != nil {
		if *o.MaxTokens <= 0 {
			return r, errors.New("max tokens must be positive")
		}
		r.MaxTokens = *o.MaxTokens
	}
	if ro := o.ReasoningOptions; ro != nil {
		r.Thinking = ro.Type != provider.ReasoningTypeDisabled && (ro.Type == provider.ReasoningTypeAdaptive || ro.Effort != "")
		if r.Thinking {
			r.ReasoningEffort = string(ro.Effort)
		}
	}
	if o.CompactionOptions != nil && o.CompactionOptions.Trigger {
		return r, errors.New("native compaction is unavailable")
	}
	if len(messages) == 0 {
		return r, errors.New("expected chat messages")
	}
	var system strings.Builder
	if o.Schema != nil {
		system.WriteString("Return only a JSON object.")
		if o.Schema.Properties != nil {
			schema, err := json.Marshal(o.Schema.Properties)
			if err != nil {
				return r, err
			}
			fmt.Fprintf(&system, " Follow this JSON schema.\n%s", schema)
		}
	}
	if len(o.Tools) > 0 && (o.ToolOptions == nil || o.ToolOptions.Choice != provider.ToolChoiceNone) {
		for _, t := range provider.FlattenTools(o.Tools) {
			if t.Kind != provider.ToolKindFunction {
				return r, provider.UnsupportedToolError(t)
			}
			r.Tools = append(r.Tools, engine.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
		}
		if o.ToolOptions != nil {
			if o.ToolOptions.Choice == provider.ToolChoiceAny {
				system.WriteString("\nYou must call a function.")
			}
			if o.ToolOptions.DisableParallelToolCalls {
				system.WriteString("\nCall at most one function.")
			}
		}
	}
	names := map[string]string{}
	for _, m := range messages {
		start := len(r.Messages)
		var parts []string
		var calls []engine.ToolCall
		flush := func() {
			r.Messages = append(r.Messages, engine.Message{Role: string(m.Role), Text: strings.Join(parts, "\n\n"), ToolCalls: calls})
			parts, calls = nil, nil
		}
		for _, p := range m.Content {
			// Text following an invocation belongs after it in the template.
			if len(calls) > 0 && (p.Text != "" || p.Refusal != "" || p.JSON != "") {
				flush()
			}
			switch {
			case p.File != nil:
				return r, errors.New("this engine only accepts text")
			case p.AdditionalTools != nil || p.CompactionTrigger:
				return r, errors.New("unsupported positional tools or compaction trigger")
			case p.ToolCall != nil:
				call := provider.NormalizeToolCallArguments(*p.ToolCall)
				name := provider.FlattenToolName(call)
				names[call.ID] = name
				calls = append(calls, engine.ToolCall{Name: name, Arguments: json.RawMessage(call.Arguments)})
			case p.ToolResult != nil:
				var result strings.Builder
				for _, item := range p.ToolResult.Parts {
					if item.File != nil || item.ToolReference != "" {
						return r, errors.New("expected text tool result")
					}
					result.WriteString(item.Text)
				}
				if len(parts)+len(calls) > 0 {
					flush()
				}
				name := names[p.ToolResult.ID]
				if name == "" {
					name = provider.FlattenToolName(provider.ToolCall{Name: p.ToolResult.Name, Namespace: p.ToolResult.Namespace})
				}
				r.Messages = append(r.Messages, engine.Message{Role: "tool", Name: name, Text: result.String()})
			case p.Text != "":
				parts = append(parts, p.Text)
			case p.Refusal != "":
				parts = append(parts, p.Refusal)
			case p.JSON != "":
				parts = append(parts, p.JSON)
			}
			if p.CacheControl != nil && r.Cache.Explicit {
				if p.ToolCall != nil {
					flush()
				}
				if p.ToolResult != nil || p.ToolCall != nil {
					r.Cache.ThroughMessage = len(r.Messages)
					r.Cache.ThroughByte = 0
				} else {
					r.Cache.ThroughMessage = len(r.Messages) + 1
					r.Cache.ThroughByte = len(strings.Join(parts, "\n\n"))
				}
				r.Cache.TTL = defaultTTL
				if ttl := cacheTTL(p.CacheControl.Retention); ttl != 0 {
					r.Cache.TTL = ttl
				}
			}
		}
		if len(parts)+len(calls) > 0 || len(r.Messages) == start {
			flush()
		}
	}
	if system.Len() > 0 {
		first := r.Messages[0]
		if first.Role == "system" {
			r.Messages[0].Text += "\n\n" + strings.TrimSpace(system.String())
		} else {
			if r.Cache.ThroughMessage > 0 {
				r.Cache.ThroughMessage++
			}
			r.Messages = append([]engine.Message{{Role: "system", Text: strings.TrimSpace(system.String())}}, r.Messages...)
		}
	}
	return r, nil
}

func cacheTTL(retention provider.CacheRetention) time.Duration {
	switch retention {
	case provider.CacheRetentionStandard:
		return 30 * time.Minute
	case provider.CacheRetentionExtended:
		return 12 * time.Hour
	}
	return 0
}
