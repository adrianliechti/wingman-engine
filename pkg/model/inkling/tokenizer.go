// Package inkling implements the Inkling 2 Mini looped text model.
package inkling

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

const (
	user      = "<|message_user|>"
	assistant = "<|message_model|>"
	system    = "<|message_system|>"
	tool      = "<|message_tool|>"
	text      = "<|content_text|>"
	invoke    = "<|content_invoke_tool_json|>"
	xml       = "<|content_xml|>"
	thinking  = "<|content_thinking|>"
	end       = "<|end_message|>"
	eos       = "<|content_model_end_sampling|>"
)

func Configure(t *tokenizer.BPE, stop int) error {
	for _, tag := range []string{user, assistant, system, tool, text, thinking, end, eos} {
		if _, ok := t.Added[tag]; !ok {
			return fmt.Errorf("missing Inkling marker %q", tag)
		}
	}
	if t.Added[eos] != stop {
		return fmt.Errorf("Inkling tokenizer and config disagree on EOS")
	}
	t.Split = tokenizer.WordSplitter(true)
	return nil
}

// Chat renders the text portion of chat_template.jinja. The model generates
// its own role and content markers. There is no BOS or generation suffix.
func Chat(t *tokenizer.BPE, messages []model.Message, effort string, generation bool) ([]int, error) {
	return ChatWithTools(t, messages, nil, effort, generation)
}

func ChatWithTools(t *tokenizer.BPE, messages []model.Message, tools []model.Tool, effort string, generation bool) ([]int, error) {
	var ids []int
	if len(tools) > 0 {
		if _, ok := t.Added[xml]; !ok {
			return nil, fmt.Errorf("missing Inkling tool declaration marker")
		}
		specs := make([]map[string]any, len(tools))
		for i, f := range tools {
			params := f.Parameters
			if params == nil {
				params = map[string]any{}
			}
			specs[i] = map[string]any{"name": f.Name, "description": f.Description, "parameters": params, "type": "function"}
		}
		data, err := json.Marshal(specs)
		if err != nil {
			return nil, err
		}
		ids = append(ids, t.Added[system])
		ids = append(ids, t.Encode("tool_declare")...)
		ids = append(ids, t.Added[xml])
		ids = append(ids, t.Encode(string(data))...)
		ids = append(ids, t.Added[end])
	}
	send := func(role, s string) {
		ids = append(ids, t.Added[role], t.Added[text])
		ids = append(ids, t.Encode(s)...)
		ids = append(ids, t.Added[end])
	}
	level, ok := map[string]string{
		"off": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7",
		"high": "0.9", "xhigh": "0.99", "max": "0.99",
	}[effort]
	if !ok {
		return nil, fmt.Errorf("unsupported Inkling effort %q", effort)
	}
	sendEffort := func() {
		send(system, "Thinking effort level: "+level)
	}
	emitted := false
	for _, m := range messages {
		var role string
		switch m.Role {
		case "system", "developer":
			role = system
		case "user":
			role = user
		case "assistant":
			role = assistant
		case "tool":
			role = tool
		default:
			return nil, fmt.Errorf("unsupported Inkling role %q", m.Role)
		}
		if role != system && !emitted {
			sendEffort()
			emitted = true
		}
		if len(m.Parts) > 0 {
			for _, p := range m.Parts {
				ids = append(ids, t.Added[role])
				if role == tool {
					ids = append(ids, t.Encode(m.Name)...)
				}
				if p.Text != "" {
					ids = append(ids, t.Added[text])
					ids = append(ids, t.Encode(p.Text)...)
				} else {
					marker, ok := t.Added["<|content_image|>"]
					if !ok {
						return nil, fmt.Errorf("missing Inkling image marker")
					}
					ids = append(ids, marker, model.MediaMarker)
				}
				ids = append(ids, t.Added[end])
			}
		} else if role == tool {
			ids = append(ids, t.Added[tool])
			ids = append(ids, t.Encode(m.Name)...)
			ids = append(ids, t.Added[text])
			ids = append(ids, t.Encode(m.Text)...)
			ids = append(ids, t.Added[end])
		} else if m.Text != "" || len(m.ToolCalls) == 0 {
			send(role, m.Text)
		}
		for _, call := range m.ToolCalls {
			marker, ok := t.Added[invoke]
			if !ok {
				return nil, fmt.Errorf("missing Inkling invocation marker")
			}
			body, err := json.Marshal(invocation{Name: call.Name, Args: call.Arguments})
			if err != nil {
				return nil, err
			}
			ids = append(ids, t.Added[assistant])
			ids = append(ids, t.Encode(call.Name)...)
			ids = append(ids, marker)
			ids = append(ids, t.Encode(string(body))...)
			ids = append(ids, t.Added[end])
		}
		if role == assistant {
			ids = append(ids, t.Added[eos])
		}
	}
	// A system-only cache probe must end before the effort block, which
	// follows any remaining system messages in the complete request.
	if generation && !emitted {
		sendEffort()
	}
	return ids, nil
}

type invocation struct {
	Name string          `json:"name"`
	Args json.RawMessage `json:"args"`
}

// Only a model header can open a text or invocation body. In particular,
// private thinking and tool results never become assistant output.
type Recipient struct {
	Tools                    bool
	header, visible, calling bool
	name, body               strings.Builder
}

// Visible filters a text-only stream. Use Push for tool-enabled streams.
func (r *Recipient) Visible(piece string) bool {
	visible, _, _ := r.Push(piece)
	return visible
}

func (r *Recipient) Push(piece string) (bool, *model.ToolCall, error) {
	if r.calling {
		if piece == end {
			var f invocation
			if err := json.Unmarshal([]byte(r.body.String()), &f); err != nil || f.Name != r.name.String() {
				return false, nil, fmt.Errorf("invalid Inkling invocation")
			}
			call := &model.ToolCall{Name: f.Name, Arguments: f.Args}
			if !call.Valid() {
				return false, nil, fmt.Errorf("invalid Inkling arguments")
			}
			*r = Recipient{Tools: r.Tools}
			return false, call, nil
		}
		switch piece {
		case eos, assistant, thinking, system, user, tool, invoke, text, xml, "<|content_invoke_tool_text|>":
			return false, nil, fmt.Errorf("incomplete Inkling invocation")
		}
		r.body.WriteString(piece)
		return false, nil, nil
	}
	switch piece {
	case assistant:
		*r = Recipient{Tools: r.Tools, header: true}
	case text:
		r.visible, r.header = r.header, false
	case invoke:
		r.calling, r.header, r.visible = r.header && r.Tools, false, false
	case thinking, end, system, user, tool, eos, xml, "<|content_invoke_tool_text|>":
		*r = Recipient{Tools: r.Tools}
	default:
		if r.header && r.Tools {
			r.name.WriteString(piece)
		}
		return r.visible, nil, nil
	}
	return false, nil, nil
}
