// Package local adapts an embedded engine to Wingman's completion contract.
package local

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"iter"
	"strings"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/media"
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
		if req.JSONSchema != nil || req.StrictTools || req.RequireTool {
			decoder.thinking = false
			// Structured text is already a complete validated answer. A
			// literal tool delimiter inside it must remain ordinary text.
			decoder.literal = !req.RequireTool
		}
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
		r.JSONSchema = o.Schema.Properties
		if r.JSONSchema == nil {
			r.JSONSchema = map[string]any{"type": "object"}
		}
	}
	r.RequireTool = o.ToolOptions != nil && o.ToolOptions.Choice == provider.ToolChoiceAny
	if len(o.Tools) > 0 && (o.ToolOptions == nil || o.ToolOptions.Choice != provider.ToolChoiceNone) {
		for _, t := range provider.FlattenTools(o.Tools) {
			if t.Kind != provider.ToolKindFunction {
				return r, provider.UnsupportedToolError(t)
			}
			r.Tools = append(r.Tools, engine.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
			r.StrictTools = r.StrictTools || t.Strict != nil && *t.Strict
		}
		if o.ToolOptions != nil {
			if o.ToolOptions.DisableParallelToolCalls && !r.RequireTool && !r.StrictTools && r.JSONSchema == nil {
				system.WriteString("\nCall at most one function.")
			}
		}
	}
	pixels := 64 << 20
	imagePart := func(f *provider.File) (engine.Part, error) {
		if f.URI() != "" || (f.ContentType != "" && !strings.HasPrefix(f.ContentType, "image/")) {
			return engine.Part{}, errors.New("expected an inline image")
		}
		img, err := media.Decode(bytes.NewReader(f.Content), &pixels)
		return engine.Part{Image: img}, err
	}
	names := map[string]string{}
	for _, m := range messages {
		start := len(r.Messages)
		var parts []engine.Part
		var hasImage bool
		var calls []engine.ToolCall
		flush := func() {
			msg := engine.Message{Role: string(m.Role), ToolCalls: calls}
			if hasImage {
				msg.Parts = parts
			} else {
				var text []string
				for _, part := range parts {
					text = append(text, part.Text)
				}
				msg.Text = strings.Join(text, "\n\n")
				if r.Cache.ThroughMessage == len(r.Messages)+1 && r.Cache.ThroughPart > 0 {
					r.Cache.ThroughByte = len(strings.Join(text[:r.Cache.ThroughPart], "\n\n"))
					r.Cache.ThroughPart = 0
				}
			}
			r.Messages = append(r.Messages, msg)
			parts, calls, hasImage = nil, nil, false
		}
		for _, p := range m.Content {
			// Text following an invocation belongs after it in the template.
			if len(calls) > 0 && (p.Text != "" || p.Refusal != "" || p.JSON != "") {
				flush()
			}
			switch {
			case p.File != nil:
				if m.Role != provider.MessageRoleUser {
					return r, errors.New("images require user or tool content")
				}
				part, err := imagePart(p.File)
				if err != nil {
					return r, err
				}
				hasImage = true
				parts = append(parts, part)
			case p.AdditionalTools != nil || p.CompactionTrigger:
				return r, errors.New("unsupported positional tools or compaction trigger")
			case p.ToolCall != nil:
				call := provider.NormalizeToolCallArguments(*p.ToolCall)
				name := provider.FlattenToolName(call)
				names[call.ID] = name
				calls = append(calls, engine.ToolCall{Name: name, Arguments: json.RawMessage(call.Arguments)})
			case p.ToolResult != nil:
				var result []engine.Part
				var text strings.Builder
				multimodal := false
				for _, item := range p.ToolResult.Parts {
					if item.ToolReference != "" {
						return r, errors.New("unexpected tool reference")
					}
					if item.Text != "" {
						text.WriteString(item.Text)
						result = append(result, engine.Part{Text: item.Text})
					}
					if item.File != nil {
						part, err := imagePart(item.File)
						if err != nil {
							return r, err
						}
						result = append(result, part)
						multimodal = true
					}
				}
				if len(parts)+len(calls) > 0 {
					flush()
				}
				name := names[p.ToolResult.ID]
				if name == "" {
					name = provider.FlattenToolName(provider.ToolCall{Name: p.ToolResult.Name, Namespace: p.ToolResult.Namespace})
				}
				msg := engine.Message{Role: "tool", Name: name, Text: text.String()}
				if multimodal {
					msg.Text, msg.Parts = "", result
				}
				r.Messages = append(r.Messages, msg)
			case p.Text != "":
				parts = append(parts, engine.Part{Text: p.Text})
			case p.Refusal != "":
				parts = append(parts, engine.Part{Text: p.Refusal})
			case p.JSON != "":
				parts = append(parts, engine.Part{Text: p.JSON})
			}
			if p.CacheControl != nil && r.Cache.Explicit {
				if p.ToolCall != nil {
					flush()
				}
				if p.ToolResult != nil || p.ToolCall != nil {
					r.Cache.ThroughMessage = len(r.Messages)
					r.Cache.ThroughByte, r.Cache.ThroughPart = 0, 0
				} else {
					r.Cache.ThroughMessage = len(r.Messages) + 1
					r.Cache.ThroughByte, r.Cache.ThroughPart = 0, len(parts)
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
