package gemma

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func Configure(t *tokenizer.BPE, bos, eos int) error {
	for _, s := range []string{"<bos>", "<eos>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>",
		"<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", quote} {
		if _, ok := t.Added[s]; !ok {
			return fmt.Errorf("missing Gemma token %q", s)
		}
	}
	if t.Added["<bos>"] != bos || t.Added["<eos>"] != eos {
		return fmt.Errorf("Gemma tokenizer and config disagree on BOS/EOS")
	}
	return nil
}

// Join adjacent text before BPE. A control token or a media slot always
// terminates a piece, including the newline immediately before the slot.
type prompt struct {
	t    *tokenizer.BPE
	ids  []int
	text strings.Builder
}

func (p *prompt) flush() {
	p.ids = append(p.ids, p.t.Encode(p.text.String())...)
	p.text.Reset()
}

func (p *prompt) control(tag string) {
	p.flush()
	p.ids = append(p.ids, p.t.Added[tag])
}

func (p *prompt) media() {
	p.flush()
	p.ids = append(p.ids, model.MediaMarker)
}

func (p *prompt) function(s string) {
	for {
		before, rest, found := strings.Cut(s, quote)
		p.text.WriteString(before)
		if !found {
			break
		}
		p.control(quote)
		s = rest
	}
}

func (p *prompt) end() { p.control("<turn|>"); p.text.WriteByte('\n') }

func visible(s string) string {
	var b strings.Builder
	for _, part := range strings.Split(s, "<channel|>") {
		before, _, _ := strings.Cut(part, "<|channel>")
		b.WriteString(before)
	}
	return strings.TrimSpace(b.String())
}

func (p *prompt) content(m model.Message) {
	if m.Role == "assistant" {
		p.text.WriteString(visible(m.Text))
		return
	}
	p.text.WriteString(strings.TrimSpace(m.Text))
	for _, part := range m.Parts {
		if part.Text != "" {
			p.text.WriteString(strings.TrimSpace(part.Text))
		} else {
			p.media()
		}
	}
}

func (p *prompt) response(m model.Message, name string) error {
	if m.Name != "" {
		name = m.Name
	}
	if !validName(name) {
		return fmt.Errorf("invalid tool response name %q", name)
	}
	text := m.Text
	for _, part := range m.Parts {
		text += part.Text
	}
	p.control("<|tool_response>")
	p.function("response:" + name + "{value:" + quoted(text) + "}")
	p.control("<tool_response|>")
	for _, part := range m.Parts {
		if part.Text == "" {
			p.media()
		}
	}
	return nil
}

func ChatWithTools(t *tokenizer.BPE, messages []model.Message, tools []model.Tool, effort string, generation bool) ([]int, error) {
	p := prompt{t: t}
	p.control("<bos>")
	thinking := effort != "" && effort != "off" && effort != "none"
	hasSystem := len(messages) > 0 && (messages[0].Role == "system" || messages[0].Role == "developer")
	if thinking || hasSystem || len(tools) > 0 {
		p.control("<|turn>")
		p.text.WriteString("system\n")
		if thinking {
			p.control("<|think|>")
			p.text.WriteByte('\n')
		}
		if hasSystem {
			p.content(messages[0])
			messages = messages[1:]
		}
		for _, tool := range tools {
			decl, err := declaration(tool)
			if err != nil {
				return nil, err
			}
			p.control("<|tool>")
			p.function(decl)
			p.control("<tool|>")
		}
		p.end()
	}
	continuation, called, responded := false, false, false
	for i := 0; i < len(messages); i++ {
		m := messages[i]
		role := m.Role
		switch role {
		case "assistant":
			role = "model"
		case "user", "system", "developer":
			// Only the initial instruction is folded into the system turn.
		default:
			return nil, fmt.Errorf("unexpected Gemma role %q", m.Role)
		}
		assistant := m.Role == "assistant"
		if !continuation {
			p.control("<|turn>")
			p.text.WriteString(role)
			p.text.WriteByte('\n')
		}
		called, responded = len(m.ToolCalls) != 0, false
		for _, call := range m.ToolCalls {
			if !assistant || !call.Valid() || !validName(call.Name) {
				return nil, fmt.Errorf("invalid Gemma tool call")
			}
			var args map[string]any
			d := json.NewDecoder(strings.NewReader(string(call.Arguments)))
			d.UseNumber()
			if err := d.Decode(&args); err != nil {
				return nil, err
			}
			p.control("<|tool_call>")
			p.function("call:" + call.Name + argument(args))
			p.control("<tool_call|>")
		}
		for j := 0; called && i+1 < len(messages) && messages[i+1].Role == "tool"; j++ {
			i++
			name := "unknown"
			if j < len(m.ToolCalls) {
				name = m.ToolCalls[j].Name
			}
			if err := p.response(messages[i], name); err != nil {
				return nil, err
			}
			responded = true
		}
		p.content(m)
		continuation = assistant && i+1 < len(messages) && messages[i+1].Role == "assistant" && (!called || responded)
		switch {
		case called && !responded:
			p.control("<|tool_response>")
		case continuation:
		case responded && strings.TrimSpace(m.Text) == "" && i+1 == len(messages):
		default:
			p.end()
		}
	}
	if generation {
		if !called {
			p.control("<|turn>")
			p.text.WriteString("model\n")
			if !thinking {
				p.control("<|channel>")
				p.text.WriteString("thought\n")
				p.control("<channel|>")
			}
		} else if responded && thinking {
			p.control("<|channel>")
			p.text.WriteString("thought\n")
		}
	}
	p.flush()
	return p.ids, nil
}
