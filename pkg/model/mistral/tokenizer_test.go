package mistral

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func tekkenFixture(t *testing.T) *tokenizer.BPE {
	t.Helper()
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
	for i, s := range []string{"<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[THINK]", "[/THINK]"} {
		tok.Added[s] = 270 + i
	}
	return tok
}

func TestTekkenEffort(t *testing.T) {
	tok := tekkenFixture(t)
	user := []model.Message{{Role: "user", Text: "Hello"}}
	for effort, setting := range map[string]string{
		"off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
	} {
		ids, err := Chat(tok, user, effort, true)
		if err != nil {
			t.Fatal(err)
		}
		want := []int{tok.Added["<s>"], tok.Added["[MODEL_SETTINGS]"]}
		want = append(want, tok.Encode(`{"reasoning_effort": "`+setting+`"}`)...)
		want = append(want, tok.Added["[/MODEL_SETTINGS]"], tok.Added["[INST]"])
		want = append(want, tok.Encode("Hello")...)
		want = append(want, tok.Added["[/INST]"])
		if !slices.Equal(ids, want) {
			t.Fatalf("%s: got %v, want %v", effort, ids, want)
		}
	}
}

func TestTekkenSystemOnly(t *testing.T) {
	tok := tekkenFixture(t)
	messages := []model.Message{{Role: "system", Text: "Be brief."}}
	prefix, err := Chat(tok, messages, "high", false)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := Chat(tok, messages, "high", true)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(prefix, tok.Added["[MODEL_SETTINGS]"]) {
		t.Fatalf("unexpected settings in cache prefix %v", prefix)
	}
	want := append(prefix, tok.Added["[MODEL_SETTINGS]"])
	want = append(want, tok.Encode(`{"reasoning_effort": "high"}`)...)
	want = append(want, tok.Added["[/MODEL_SETTINGS]"])
	if !slices.Equal(prompt, want) {
		t.Fatalf("system prompt %v, want %v", prompt, want)
	}
}

func TestTekkenToolHistory(t *testing.T) {
	tok := tekkenFixture(t)
	tools := []model.Tool{{Name: "read", Description: "Read", Parameters: map[string]any{"type": "object"}}}
	history := []model.Message{
		{Role: "system", Text: "Be brief."},
		{Role: "developer", Text: "Read only."},
		{Role: "user", Text: "Show [ARGS]."},
		{Role: "assistant", ToolCalls: []model.ToolCall{{Name: "read", Arguments: []byte(`{"file_path":"paths.go"}`)}}},
		{Role: "tool", Name: "read", Text: "[TOOL_CALLS]"},
	}
	prefix, err := ChatWithTools(tok, history[:2], tools, "high", false)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := ChatWithTools(tok, history[:3], tools, "high", true)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := ChatWithTools(tok, history, tools, "high", true)
	if err != nil {
		t.Fatal(err)
	}
	var want []int
	for _, s := range []string{
		"<s>", "[SYSTEM_PROMPT]", "Be brief.", "[/SYSTEM_PROMPT]",
		"[SYSTEM_PROMPT]", "Read only.", "[/SYSTEM_PROMPT]",
		"[AVAILABLE_TOOLS]", `[{"function":{"description":"Read","name":"read","parameters":{"type":"object"}},"type":"function"}]`, "[/AVAILABLE_TOOLS]",
		"[MODEL_SETTINGS]", `{"reasoning_effort": "high"}`, "[/MODEL_SETTINGS]",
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
	if !slices.Equal(ids, want) {
		t.Fatalf("tool history %v, want %v", ids, want)
	}
	if !slices.Equal(prefix, want[:slices.Index(want, tok.Added["[AVAILABLE_TOOLS]"])]) {
		t.Fatalf("unexpected system cache prefix %v", prefix)
	}
	if !slices.Equal(prompt, want[:slices.Index(want, tok.Added["[TOOL_CALLS]"])]) {
		t.Fatalf("first generation prompt differs from replay %v", prompt)
	}
}
