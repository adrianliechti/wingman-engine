// Package model defines the input shared by model-specific chat templates.
package model

import (
	"bytes"
	"encoding/json"
	"errors"
	"image"
	"strings"
)

// ErrInvalidRequest identifies caller input that cannot be used by the model.
var ErrInvalidRequest = errors.New("invalid request")

// Message uses ToolCalls for assistant invocations and Name for tool results.
type Message struct {
	Role, Text string
	Parts      []Part // ordered user or tool content, mutually exclusive with Text
	Name       string
	ToolCalls  []ToolCall
}

// Part carries exactly one of Text, Image or Video. Video holds sampled
// frames in presentation order. FPS is their sampling rate (default 2).
type Part struct {
	Text  string
	Image image.Image
	Video []image.Image
	FPS   float64
}

// MediaMarker is an intermediate template slot outside every vocabulary.
// Ordinary text, including literal control strings, cannot create one.
const MediaMarker = -1

func (m Message) AppendContent(ids []int, prefix, suffix string, encode func(string) []int) []int {
	if len(m.Parts) == 0 {
		return append(ids, encode(prefix+m.Text+suffix)...)
	}
	var text strings.Builder
	text.WriteString(prefix)
	for _, p := range m.Parts {
		if p.Text != "" {
			text.WriteString(p.Text)
			continue
		}
		ids = append(ids, encode(text.String())...)
		ids = append(ids, MediaMarker)
		text.Reset()
	}
	text.WriteString(suffix)
	return append(ids, encode(text.String())...)
}

type Tool struct {
	Description string         `json:"description"`
	Name        string         `json:"name"`
	Parameters  map[string]any `json:"parameters"`
}

type ToolCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

func (c ToolCall) Valid() bool {
	args := bytes.TrimSpace(c.Arguments)
	return c.Name != "" && len(args) > 0 && args[0] == '{' && json.Valid(args)
}

// TextArguments converts the literal parameter bodies used by Qwen and Muse.
// Preserve string values (including Go source and newlines) verbatim.
func TextArguments(params map[string]string, schema map[string]any) (json.RawMessage, error) {
	props, _ := schema["properties"].(map[string]any)
	args := make(map[string]any, len(params))
	for key, value := range params {
		prop, _ := props[key].(map[string]any)
		switch prop["type"] {
		case "integer", "number", "boolean", "object", "array", "null":
			args[key] = json.RawMessage(value)
		default:
			args[key] = value
		}
	}
	return json.Marshal(args)
}

// LiteralArguments unwraps strings for the tagged Qwen4 and Muse formats.
// Other values retain their JSON representation.
func (c ToolCall) LiteralArguments() (map[string]string, error) {
	var args map[string]json.RawMessage
	if err := json.Unmarshal(c.Arguments, &args); err != nil {
		return nil, err
	}
	values := make(map[string]string, len(args))
	for name, raw := range args {
		v := string(raw)
		if strings.HasPrefix(v, "\"") {
			if err := json.Unmarshal(raw, &v); err != nil {
				return nil, err
			}
		}
		values[name] = v
	}
	return values, nil
}
