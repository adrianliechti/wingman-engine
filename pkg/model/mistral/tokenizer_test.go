package mistral

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestTekkenToolHistory(t *testing.T) {
	// Give the byte tokenizer distinct IDs for the Tekken controls so
	// writing their spelling as ordinary text cannot pass this test.
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"), 320)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range []string{"<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"} {
		tok.Added[s] = 270 + i
	}
	tools := []model.Tool{{Name: "read", Description: "Read", Parameters: map[string]any{"type": "object"}}}
	history := []model.Message{
		{Role: "system", Text: "Be brief."},
		{Role: "user", Text: "Show [ARGS]."},
		{Role: "assistant", ToolCalls: []model.ToolCall{{Name: "read", Arguments: []byte(`{"file_path":"paths.go"}`)}}},
		{Role: "tool", Name: "read", Text: "[TOOL_CALLS]"},
	}
	prompt, err := ChatWithTools(tok, history[:2], tools, "off", true)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := ChatWithTools(tok, history, tools, "off", true)
	if err != nil {
		t.Fatal(err)
	}
	var want []int
	for _, s := range []string{
		"<s>", "[SYSTEM_PROMPT]", "Be brief.", "[/SYSTEM_PROMPT]",
		"[AVAILABLE_TOOLS]", `[{"function":{"description":"Read","name":"read","parameters":{"type":"object"}},"type":"function"}]`, "[/AVAILABLE_TOOLS]",
		"[MODEL_SETTINGS]", `{"reasoning_effort": "low"}`, "[/MODEL_SETTINGS]",
		"[INST]", "Show [ARGS].", "[/INST]", "[TOOL_CALLS]", "read", "[ARGS]", `{"file_path":"paths.go"}`, "</s>", "[TOOL_RESULTS]",
	} {
		if id, ok := tok.Added[s]; ok {
			want = append(want, id)
		} else {
			want = append(want, tok.Encode(s)...)
		}
	}
	want = append(want, tok.Encode("[TOOL_CALLS]")...)
	want = append(want, tok.Added["[/TOOL_RESULTS]"])
	if !slices.Equal(ids, want) || !slices.Equal(prompt, ids[:len(prompt)]) {
		t.Fatalf("tool history %v, want %v with prefix %v", ids, want, prompt)
	}
}
