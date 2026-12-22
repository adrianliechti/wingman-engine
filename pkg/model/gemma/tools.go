package gemma

import (
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const quote = `<|"|>`

func validName(s string) bool {
	return s != "" && !strings.ContainsAny(s, "<>\"\r\n\t {}[],:")
}

func quoted(s string) string { return quote + strings.ReplaceAll(s, quote, `<| " |>`) + quote }

// Jinja's dictsort compares lowercase keys. Break ties deterministically
// because Go maps do not retain insertion order.
func keyOrder(a, b string) int {
	return cmp.Or(strings.Compare(strings.ToLower(a), strings.ToLower(b)), strings.Compare(a, b))
}

// Function arguments use bare keys and a dedicated string delimiter.
func argument(value any) string {
	switch v := value.(type) {
	case string:
		return quoted(v)
	case []any:
		parts := make([]string, len(v))
		for i, x := range v {
			parts[i] = argument(x)
		}
		return "[" + strings.Join(parts, ",") + "]"
	case map[string]any:
		var parts []string
		for _, key := range slices.SortedFunc(maps.Keys(v), keyOrder) {
			parts = append(parts, key+":"+argument(v[key]))
		}
		return "{" + strings.Join(parts, ",") + "}"
	default:
		b, _ := json.Marshal(v)
		return string(b)
	}
}

func properties(params map[string]any) map[string]any {
	fields := map[string]any{}
	for k, v := range params {
		item, _ := v.(map[string]any)
		fields[k] = schema(item, false)
	}
	return fields
}

// Array items retain additional constraints and may have a union of types.
func arrayItems(items map[string]any) map[string]any {
	out := map[string]any{}
	for k, v := range items {
		if v == nil {
			continue
		}
		switch k {
		case "type":
			switch types := v.(type) {
			case string:
				v = strings.ToUpper(types)
			case []any:
				upper := make([]any, len(types))
				for i, typ := range types {
					upper[i] = strings.ToUpper(fmt.Sprint(typ))
				}
				v = upper
			}
		case "properties":
			props, _ := v.(map[string]any)
			v = properties(props)
		}
		out[k] = v
	}
	return out
}

func schema(params map[string]any, root bool) map[string]any {
	out := map[string]any{}
	kind, _ := params["type"].(string)
	kind = strings.ToUpper(kind)
	if root && kind == "" {
		kind = "OBJECT"
	}
	out["type"] = kind
	if !root {
		if desc, _ := params["description"].(string); desc != "" {
			out["description"] = desc
		}
		if flag, _ := params["nullable"].(bool); flag {
			out["nullable"] = true
		}
	}
	switch kind {
	case "STRING":
		if values, _ := params["enum"].([]any); len(values) > 0 {
			out["enum"] = values
		}
	case "ARRAY":
		if items, _ := params["items"].(map[string]any); len(items) > 0 {
			out["items"] = arrayItems(items)
		}
	case "OBJECT":
		props, _ := params["properties"].(map[string]any)
		if !root || len(props) > 0 {
			out["properties"] = properties(props)
		}
		if required, _ := params["required"].([]any); len(required) > 0 {
			out["required"] = required
		}
	}
	return out
}

func declaration(tool model.Tool) (string, error) {
	if !validName(tool.Name) {
		return "", fmt.Errorf("invalid tool name %q", tool.Name)
	}
	s := "declaration:" + tool.Name + "{description:" + quoted(tool.Description)
	if len(tool.Parameters) > 0 {
		// Normalize typed Go collections (e.g. []string) to JSON values.
		data, err := json.Marshal(tool.Parameters)
		if err != nil {
			return "", err
		}
		var params map[string]any
		if err = json.Unmarshal(data, &params); err != nil {
			return "", err
		}
		s += ",parameters:" + argument(schema(params, true))
	}
	return s + "}", nil
}

// Convert Gemma's object syntax to JSON, consuming delimited strings as a
// whole so literal braces, commas and newlines cannot change the structure.
func parseCall(s string) (*model.ToolCall, error) {
	name, body, ok := strings.Cut(strings.TrimSpace(s), "{")
	if !ok || !strings.HasPrefix(name, "call:") {
		return nil, fmt.Errorf("invalid Gemma tool call")
	}
	name = strings.TrimSpace(strings.TrimPrefix(name, "call:"))
	if !validName(name) {
		return nil, fmt.Errorf("invalid Gemma tool name %q", name)
	}
	var b strings.Builder
	b.WriteByte('{')
	for len(body) > 0 {
		switch {
		case strings.HasPrefix(body, quote):
			value, rest, found := strings.Cut(body[len(quote):], quote)
			if !found {
				return nil, fmt.Errorf("unterminated Gemma tool string")
			}
			raw, _ := json.Marshal(value)
			b.Write(raw)
			body = rest
		case body[0] == '"':
			var value string
			d := json.NewDecoder(strings.NewReader(body))
			if err := d.Decode(&value); err != nil {
				return nil, err
			}
			b.WriteString(body[:d.InputOffset()])
			body = body[d.InputOffset():]
		case strings.ContainsRune("{}[],: \t\n\r", rune(body[0])):
			b.WriteByte(body[0])
			body = body[1:]
		default:
			i := strings.IndexAny(body, "{}[],: \t\n\r")
			if i < 0 {
				return nil, fmt.Errorf("incomplete Gemma tool arguments")
			}
			word := body[:i]
			body = strings.TrimLeft(body[i:], " \n\r\t")
			if strings.HasPrefix(body, ":") {
				raw, _ := json.Marshal(word)
				b.Write(raw)
			} else {
				b.WriteString(word)
			}
		}
	}
	call := &model.ToolCall{Name: name, Arguments: json.RawMessage(b.String())}
	if !call.Valid() {
		return nil, fmt.Errorf("invalid Gemma tool arguments")
	}
	return call, nil
}

type Recipient struct {
	Thinking, Tools bool
	call            bool
	body            strings.Builder
}

func (r *Recipient) Push(piece string) (bool, *model.ToolCall, error) {
	if r.call {
		if piece == "<tool_call|>" {
			r.call = false
			call, err := parseCall(r.body.String())
			r.body.Reset()
			return false, call, err
		}
		r.body.WriteString(piece)
		return false, nil, nil
	}
	switch piece {
	case "<|channel>":
		r.Thinking = true
	case "<channel|>":
		r.Thinking = false
	case "<|tool_call>":
		if !r.Tools {
			return !r.Thinking, nil, nil
		}
		r.call = !r.Thinking
	case "<|think|>", "<|turn>", "<turn|>", "<|tool_response>", "<eos>":
	default:
		return !r.Thinking, nil, nil
	}
	return false, nil, nil
}
