// Package qwen implements Qwen4 text inference.
package qwen

import (
	"errors"
	"fmt"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func Chat(tok *tokenizer.BPE, messages []model.Message, effort string, generation bool) ([]int, error) {
	return ChatWithTools(tok, messages, nil, effort, generation)
}

func ChatWithTools(tok *tokenizer.BPE, messages []model.Message, tools []model.Tool, effort string, generation bool) ([]int, error) {
	start, ok := tok.Added["<|im_start|>"]
	end, ok2 := tok.Added["<|im_end|>"]
	if !ok || !ok2 {
		return nil, errors.New("chat requires Qwen ChatML markers")
	}
	var ids []int
	open, hasOpen := tok.Added["<think>"]
	closeID, hasClose := tok.Added["</think>"]
	if !hasOpen || !hasClose {
		return nil, errors.New("missing Qwen4 thinking markers")
	}
	switch effort {
	case "minimal":
		effort = "low"
	case "medium":
		effort = "high"
	case "max":
		effort = "xhigh"
	case "off", "low", "high", "xhigh":
	default:
		return nil, fmt.Errorf("unsupported Qwen4 effort %q", effort)
	}
	ids = append(ids, start)
	ids = append(ids, tok.Encode("system\nReasoning effort is set to "+effort+".")...)
	if len(tools) > 0 {
		defs, err := renderTools(tools)
		if err != nil {
			return nil, err
		}
		ids = append(ids, tok.Chat("\n\n"+defs)...)
	}
	ids = append(ids, end)
	ids = append(ids, tok.Encode("\n")...)
	for _, m := range messages {
		if m.Role == "developer" {
			m.Role = "system"
		}
		if m.Role != "system" && m.Role != "user" && m.Role != "assistant" && m.Role != "tool" {
			return nil, fmt.Errorf("unsupported role %q", m.Role)
		}
		ids = append(ids, start)
		if m.Role == "assistant" {
			ids = append(ids, tok.Encode("assistant\n")...)
			ids = append(ids, open, closeID)
			ids = append(ids, tok.Encode(strings.TrimSpace(m.Text))...)
			for _, call := range m.ToolCalls {
				f, err := renderCall(call)
				if err != nil {
					return nil, err
				}
				// Insert control tokens only at the actual call boundaries.
				ids = append(ids, tok.Chat("<tool_call>")...)
				ids = append(ids, tok.Encode(f)...)
				ids = append(ids, tok.Chat("</tool_call>")...)
			}
		} else if m.Role == "tool" {
			ids = m.AppendContent(ids, "tool\n", "\n", tok.Encode)
		} else {
			ids = m.AppendContent(ids, m.Role+"\n", "", tok.Encode)
		}
		ids = append(ids, end)
		ids = append(ids, tok.Encode("\n")...)
	}
	if !generation {
		return ids, nil
	}
	ids = append(ids, start)
	ids = append(ids, tok.Encode("assistant\n")...)
	ids = append(ids, open)
	if effort == "off" {
		ids = append(ids, closeID)
	}
	return ids, nil
}
