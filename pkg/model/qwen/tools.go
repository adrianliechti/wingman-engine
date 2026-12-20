package qwen

import "strings"

// ParseToolCall reads the body of the Qwen4 template's <tool_call>.
// Its parameter values are raw text, including newlines and source code.
// The caller uses the declared schema to distinguish strings from JSON.
func ParseToolCall(body string) (string, map[string]string, bool) {
	body = strings.TrimSpace(body)
	take := func(prefix string) (string, bool) {
		s, ok := strings.CutPrefix(body, prefix)
		if !ok {
			return "", false
		}
		key, rest, ok := strings.Cut(s, ">")
		if !ok || !validName(key) {
			return "", false
		}
		body = rest
		return key, true
	}
	name, ok := take("<function=")
	if !ok {
		return "", nil, false
	}
	params := make(map[string]string)
	for {
		body = strings.TrimSpace(body)
		if body == "</function>" {
			return name, params, true
		}
		key, ok := take("<parameter=")
		if _, exists := params[key]; !ok || exists {
			return "", nil, false
		}
		value, rest, ok := strings.Cut(body, "</parameter>")
		if !ok || strings.Contains(value, "<parameter=") || strings.Contains(value, "</function>") {
			return "", nil, false
		}
		// Only strip the two framing line breaks added by the template.
		if strings.HasPrefix(value, "\r\n") {
			value = strings.TrimSuffix(value[2:], "\r\n")
		} else {
			value = strings.TrimSuffix(strings.TrimPrefix(value, "\n"), "\n")
		}
		params[key] = value
		body = rest
	}
}
