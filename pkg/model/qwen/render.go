package qwen

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func validName(s string) bool {
	return s != "" && !strings.ContainsAny(s, "<>\n\r\t ")
}

// Qwen4 places the tool definitions in the initial reasoning-effort block.
func renderTools(tools []model.Tool) (string, error) {
	var b strings.Builder
	b.WriteString(`# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
`)
	for _, tool := range tools {
		if !validName(tool.Name) {
			return "", fmt.Errorf("invalid Qwen4 tool name")
		}
		f, err := json.Marshal(map[string]any{"type": "function", "function": tool})
		if err != nil {
			return "", err
		}
		b.Write(f)
		b.WriteByte('\n')
	}
	b.WriteString(`</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>`)
	return b.String(), nil
}

func renderCall(call model.ToolCall) (string, error) {
	if !validName(call.Name) {
		return "", fmt.Errorf("invalid Qwen4 function name")
	}
	args, err := call.LiteralArguments()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\n<function=%s>\n", call.Name)
	for _, name := range slices.Sorted(maps.Keys(args)) {
		if !validName(name) {
			return "", fmt.Errorf("invalid Qwen4 parameter name")
		}
		fmt.Fprintf(&b, "<parameter=%s>\n%s\n</parameter>\n", name, args[name])
	}
	b.WriteString("</function>\n")
	return b.String(), nil
}
