// Package model defines the input shared by model-specific chat templates.
package model

import (
	"bytes"
	"encoding/json"
	"strings"
)

// Message uses ToolCalls for assistant invocations and Name for tool results.
type Message struct {
	Role, Text string
	Name       string
	ToolCalls  []ToolCall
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
