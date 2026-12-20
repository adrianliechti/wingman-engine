package mistral

import (
	"encoding/json"
	"fmt"
	"unicode"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

var word = tokenizer.WordSplitter(false)

// Tekken v15 groups digits from the right.
func split(s string) int {
	ch, _ := utf8.DecodeRuneInString(s)
	if !unicode.IsNumber(ch) {
		return word(s)
	}
	n := 0
	var offsets [3]int
	for i, c := range s {
		if !unicode.IsNumber(c) {
			break
		}
		if n < 3 {
			offsets[n] = i + utf8.RuneLen(c)
		}
		n++
	}
	return offsets[(n-1)%3]
}

func Load(path string, vocab int) (*tokenizer.BPE, error) {
	t, err := tokenizer.LoadTekken(path, vocab, split)
	if err != nil {
		return nil, err
	}
	for _, name := range []string{"<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
		"[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"} {
		if _, ok := t.Added[name]; !ok {
			return nil, fmt.Errorf("missing Tekken marker %s", name)
		}
	}
	if t.Added["</s>"] != 2 {
		return nil, fmt.Errorf("unexpected Tekken EOS")
	}
	return t, nil
}

func Chat(t *tokenizer.BPE, messages []model.Message, effort string, generation bool) ([]int, error) {
	return ChatWithTools(t, messages, nil, effort, generation)
}

func ChatWithTools(t *tokenizer.BPE, messages []model.Message, tools []model.Tool, effort string, generation bool) ([]int, error) {
	ids := []int{t.Added["<s>"]}
	send := func(open, text, close string) {
		ids = append(ids, t.Added[open])
		ids = append(ids, t.Encode(text)...)
		ids = append(ids, t.Added[close])
	}
	// The preview reasons even when settings are omitted. Request its
	// lowest effort for interactive chat and preserve high effort on opt-in.
	var settings string
	switch effort {
	case "off", "minimal", "low":
		settings = `{"reasoning_effort": "low"}`
	case "medium", "high":
		settings = `{"reasoning_effort": "high"}`
	case "xhigh", "max":
		settings = `{"reasoning_effort": "max"}`
	default:
		return nil, fmt.Errorf("unsupported Mistral effort %q", effort)
	}
	var defs string
	if len(tools) > 0 {
		specs := make([]map[string]any, len(tools))
		for i, f := range tools {
			specs[i] = map[string]any{"type": "function", "function": f}
		}
		data, err := json.Marshal(specs)
		if err != nil {
			return nil, err
		}
		defs = string(data)
	}
	sendSettings := func() {
		if settings != "" {
			if defs != "" {
				send("[AVAILABLE_TOOLS]", defs, "[/AVAILABLE_TOOLS]")
			}
			send("[MODEL_SETTINGS]", settings, "[/MODEL_SETTINGS]")
			settings = ""
		}
	}
	for _, m := range messages {
		if m.Role != "system" && m.Role != "developer" {
			sendSettings()
		}
		switch m.Role {
		case "system", "developer":
			send("[SYSTEM_PROMPT]", m.Text, "[/SYSTEM_PROMPT]")
		case "user", "tool":
			tag := "INST"
			if m.Role == "tool" {
				tag = "TOOL_RESULTS"
			}
			ids = append(ids, t.Added["["+tag+"]"])
			ids = m.AppendContent(ids, "", "", t.Encode)
			ids = append(ids, t.Added["[/"+tag+"]"])
		case "assistant":
			ids = append(ids, t.Encode(m.Text)...)
			for _, call := range m.ToolCalls {
				ids = append(ids, t.Added["[TOOL_CALLS]"])
				ids = append(ids, t.Encode(call.Name)...)
				ids = append(ids, t.Added["[ARGS]"])
				ids = append(ids, t.Encode(string(call.Arguments))...)
			}
			ids = append(ids, t.Added["</s>"])
		default:
			return nil, fmt.Errorf("unsupported role %q", m.Role)
		}
	}
	if generation && defs != "" {
		sendSettings()
	}
	if generation && effort != "off" {
		ids = append(ids, t.Added["[THINK]"])
	}
	return ids, nil
}
