package muse

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func validName(s string) bool {
	return s != "" && !strings.ContainsAny(s, "<>\"\r\n\t &")
}

// The ATEM format uses literal text for strings, including source code.
// Each invocation has its own recipient and message.
func toolPrompt(tools []model.Tool) (string, error) {
	var b strings.Builder
	b.WriteString(`You can call a function by sending a message to its name with the following body:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
</atem:invoke>
</atem:function_calls>

Use literal text for strings and scalars, and JSON for arrays and objects. Use one message per call. You can send several consecutive tool messages.

// Tool metadata
{"name": "", "description": ""}
// Function schemas`)
	for _, f := range tools {
		if !validName(f.Name) || f.Name == "self" || f.Name == "commentary" || f.Name == "user" {
			return "", fmt.Errorf("invalid Muse tool name %q", f.Name)
		}
		if len(f.Parameters) == 0 {
			f.Parameters = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		if _, ok := f.Parameters["additionalProperties"]; !ok {
			f.Parameters = maps.Clone(f.Parameters)
			f.Parameters["additionalProperties"] = false
		}
		data, err := json.Marshal(f)
		if err != nil {
			return "", err
		}
		b.WriteByte('\n')
		b.Write(data)
	}
	return b.String(), nil
}

func renderCall(call model.ToolCall) (string, error) {
	if !validName(call.Name) {
		return "", fmt.Errorf("invalid Muse tool name")
	}
	args, err := call.LiteralArguments()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "<atem:function_calls>\n<atem:invoke name=\"%s\">\n", call.Name)
	for _, k := range slices.Sorted(maps.Keys(args)) {
		if !validName(k) {
			return "", fmt.Errorf("invalid Muse parameter name")
		}
		fmt.Fprintf(&b, "<atem:parameter name=\"%s\">%s</atem:parameter>\n", k, args[k])
	}
	b.WriteString("</atem:invoke>\n</atem:function_calls>")
	return b.String(), nil
}

// ATEM values may contain unescaped XML. Recognize only its own delimiters.
func parseCall(body, recipient string, tools []model.Tool) (*model.ToolCall, error) {
	take := func(prefix string) bool {
		var ok bool
		body, ok = strings.CutPrefix(strings.TrimSpace(body), prefix)
		return ok
	}
	name := func(open string) string {
		if !take(open) {
			return ""
		}
		var s string
		var found bool
		s, body, found = strings.Cut(body, `">`)
		if !found || !validName(s) {
			return ""
		}
		return s
	}
	if !take("<atem:function_calls>") {
		return nil, fmt.Errorf("missing Muse function call")
	}
	fn := name(`<atem:invoke name="`)
	i := slices.IndexFunc(tools, func(t model.Tool) bool { return t.Name == fn })
	if i < 0 || (fn != recipient && recipient != "tool") {
		return nil, fmt.Errorf("invalid Muse tool recipient")
	}
	params := map[string]string{}
	for !take("</atem:invoke>") {
		key := name(`<atem:parameter name="`)
		if _, ok := params[key]; ok || key == "" {
			return nil, fmt.Errorf("invalid Muse parameter")
		}
		var value string
		var ok bool
		value, body, ok = strings.Cut(body, "</atem:parameter>")
		if !ok || strings.Contains(value, "<atem:parameter ") || strings.Contains(value, "</atem:invoke>") {
			return nil, fmt.Errorf("incomplete Muse parameter")
		}
		params[key] = value
	}
	if strings.TrimSpace(body) != "</atem:function_calls>" {
		return nil, fmt.Errorf("incomplete Muse function call")
	}
	args, err := model.TextArguments(params, tools[i].Parameters)
	if err != nil {
		return nil, err
	}
	return &model.ToolCall{Name: fn, Arguments: args}, nil
}

// Recipient suppresses private reasoning and protocol headers. A tool
// recipient is distinct from assistant text mentioning a tool.
type Recipient struct {
	tools            []model.Tool
	header, target   string
	reading, visible bool
	body             strings.Builder
}

func NewRecipient(thinking bool, tools ...model.Tool) *Recipient {
	if thinking || len(tools) > 0 {
		return &Recipient{tools: tools, header: "assistant", reading: true}
	}
	return &Recipient{visible: true}
}

// Visible filters a text-only stream. Use Push for tool-enabled streams.
func (r *Recipient) Visible(piece string) bool {
	visible, _, _ := r.Push(piece)
	return visible
}

func (r *Recipient) Push(piece string) (bool, *model.ToolCall, error) {
	if r.target != "" && (piece == "<|start|>" || piece == "<|message|>") {
		return false, nil, fmt.Errorf("interrupted Muse tool call")
	}
	switch piece {
	case "<|start|>":
		*r = Recipient{tools: r.tools, reading: true}
	case "<|eom|>", "<|eot|>", "<|end_of_text|>":
		var call *model.ToolCall
		var err error
		if r.target != "" {
			call, err = parseCall(r.body.String(), r.target, r.tools)
		}
		*r = Recipient{tools: r.tools}
		return false, call, err
	case "<|message|>":
		target, ok := strings.CutPrefix(r.header, "assistant to=")
		if !r.reading || !ok {
			target = ""
		}
		*r = Recipient{tools: r.tools, visible: target == "user"}
		if len(r.tools) > 0 && target != "user" && target != "commentary" && target != "self" {
			r.target = target
		}
	default:
		if r.reading {
			if len(r.header) > 256 {
				return false, nil, fmt.Errorf("invalid Muse recipient")
			}
			r.header += piece
		} else if r.target != "" {
			r.body.WriteString(piece)
		}
		return r.visible, nil, nil
	}
	return false, nil, nil
}
