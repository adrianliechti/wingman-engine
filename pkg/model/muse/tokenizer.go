// Package muse implements Muse Glimmer text inference.
package muse

import (
	"fmt"
	"strings"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

var split = tokenizer.WordSplitter(true)

func Configure(t *tokenizer.BPE, bos, eos int) error {
	for _, marker := range []string{"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"} {
		if _, ok := t.Added[marker]; !ok {
			return fmt.Errorf("missing Muse marker %q", marker)
		}
	}
	if t.Added["<|begin_of_text|>"] != bos || t.Added["<|end_of_text|>"] != eos {
		return fmt.Errorf("Muse tokenizer and config disagree on BOS/EOS")
	}
	t.Split = split
	return nil
}

var escape = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>")

// Text-only recipient instructions from the pinned Muse chat template.
const recipients = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\"."

func Chat(t *tokenizer.BPE, messages []model.Message, effort string, generation bool) ([]int, error) {
	return ChatWithTools(t, messages, nil, effort, generation)
}

func ChatWithTools(t *tokenizer.BPE, messages []model.Message, tools []model.Tool, effort string, generation bool) ([]int, error) {
	date := time.Now().Format(time.DateOnly)
	ids := []int{t.Added["<|begin_of_text|>"]}
	header := func(role string) {
		ids = append(ids, t.Added["<|start|>"])
		ids = append(ids, t.Encode(role)...)
	}
	sendPart := func(role, body, end string) {
		header(role)
		ids = append(ids, t.Added["<|message|>"])
		ids = append(ids, t.Encode(escape.Replace(body))...)
		ids = append(ids, t.Added[end])
	}
	send := func(role, body string) {
		sendPart(role, body, "<|eot|>")
	}
	parts := []string{"You are an open source large language model trained by Meta Superintelligence Labs", "Knowledge cutoff: 2026-02-28.", "Current date: " + date + "."}
	if len(messages) > 0 && (messages[0].Role == "system" || messages[0].Role == "developer") {
		if messages[0].Text != "" {
			rewrite := strings.NewReplacer("Reasoning effort", "Reasoning strength", "Reasoning Effort", "Reasoning Strength", "reasoning effort", "reasoning strength", "REASONING EFFORT", "REASONING STRENGTH")
			parts = append(parts, rewrite.Replace(messages[0].Text))
		}
		messages = messages[1:]
	}
	targets := recipients
	if len(tools) > 0 {
		defs, err := toolPrompt(tools)
		if err != nil {
			return nil, err
		}
		parts = append(parts, defs)
		targets = strings.Replace(targets, "- \"user\":", "- \"tool\" or \"[tool name]\": the name of the tool to call.\n- \"user\":", 1)
		targets = strings.Replace(targets, "\"commentary\", \"user\".", "\"commentary\", \"[func_name] (e.g., "+tools[0].Name+")\", \"user\".", 1)
	}
	var strength string
	switch effort {
	case "off", "minimal", "low":
		strength = "8"
	case "medium":
		strength = "32"
	case "high":
		strength = "256"
	case "xhigh", "max":
		strength = "512"
	default:
		return nil, fmt.Errorf("unsupported Muse effort %q", effort)
	}
	if !strings.Contains(strings.ToLower(strings.Join(parts, " ")), "reasoning strength:") {
		parts = append(parts, "Reasoning strength: "+strength+".")
	}
	parts = append(parts, targets)
	send("system", strings.Join(parts, "\n\n"))
	for _, msg := range messages {
		switch msg.Role {
		case "assistant":
			if len(msg.ToolCalls) == 0 {
				send("assistant to=user", msg.Text)
				continue
			}
			if msg.Text != "" {
				sendPart("assistant to=commentary", msg.Text, "<|eom|>")
			}
			for i, call := range msg.ToolCalls {
				body, err := renderCall(call)
				if err != nil {
					return nil, err
				}
				end := "<|eom|>"
				if i == len(msg.ToolCalls)-1 {
					end = "<|eot|>"
				}
				sendPart("assistant to="+call.Name, body, end)
			}
		case "tool", "user", "system", "developer":
			role, prefix, suffix := msg.Role, "", ""
			if role == "tool" {
				if !validName(msg.Name) {
					return nil, fmt.Errorf("expected a named Muse tool result")
				}
				role, prefix, suffix = "tool "+msg.Name, "<tool_output name=\""+msg.Name+"\">\n", "\n</tool_output>"
			}
			header(role)
			ids = append(ids, t.Added["<|message|>"])
			ids = msg.AppendContent(ids, prefix, suffix, func(s string) []int { return t.Encode(escape.Replace(s)) })
			ids = append(ids, t.Added["<|eot|>"])
		default:
			return nil, fmt.Errorf("unsupported role %q", msg.Role)
		}
	}
	if !generation {
		return ids, nil
	}
	if effort != "off" || len(tools) > 0 {
		header("assistant")
	} else {
		header("assistant to=user")
		ids = append(ids, t.Added["<|message|>"])
	}
	return ids, nil
}
