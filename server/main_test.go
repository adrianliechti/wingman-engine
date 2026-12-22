package main

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/server/local"
)

func TestOpenAI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{Bits: 4, CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	h := handler("tiny", &local.Completer{Model: "tiny", Engine: e})
	const chat = `"model":"tiny","messages":[{"role":"user","content":"hello"}]`
	for _, tc := range []struct {
		path, body string
		code       int
		contains   []string
	}{
		{"models", "", 200, []string{`"id":"tiny"`}},
		{"chat/completions", "{" + chat + "}", 200, []string{`"content":"OK"`, `"prompt_tokens":63`, `"completion_tokens":3`, `"finish_reason":"stop"`}},
		{"chat/completions", "{" + chat + `,"stream":true}`, 200, []string{`"content":"O"`, `"content":"K"`, "data: [DONE]"}},
		{"chat/completions", "{" + chat + `,"max_tokens":1}`, 200, []string{`"content":"O"`, `"finish_reason":"length"`}},
		{"chat/completions", "{" + chat + `,"stop":"K"}`, 200, []string{`"content":"O"`, `"finish_reason":"stop"`}},
		{"responses", `{"model":"tiny","input":"hello"}`, 200, []string{`"text":"OK"`, `"status":"completed"`}},
		{"responses", `{"model":"tiny","input":"hello","stream":true}`, 200, []string{"event: response.output_text.delta", "event: response.completed"}},
		{"chat/completions", `{"model":"unknown","messages":[]}`, 404, nil},
	} {
		t.Run(tc.path, func(t *testing.T) {
			method := "POST"
			if tc.body == "" {
				method = "GET"
			}
			r := httptest.NewRequest(method, "/v1/"+tc.path, strings.NewReader(tc.body))
			r.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			h.ServeHTTP(w, r)
			if w.Code != tc.code {
				t.Fatalf("got %d %s", w.Code, w.Body.String())
			}
			if !strings.Contains(tc.body, `"stream":true`) && !json.Valid(w.Body.Bytes()) {
				t.Fatalf("invalid JSON: %s", w.Body.String())
			}
			for _, s := range tc.contains {
				if !strings.Contains(w.Body.String(), s) {
					t.Errorf("missing %s in %s", s, w.Body.String())
				}
			}
		})
	}
}

// Exercise the real Wingman handlers including provider conversions and usage.
func TestCacheControl(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{SessionCacheBytes: 32 << 20})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	h := handler("tiny", &local.Completer{Model: "tiny", Engine: e})
	send := func(path, body string) int {
		t.Helper()
		r := httptest.NewRequest("POST", "/v1/"+path, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		var response struct {
			Usage struct {
				Chat struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
				Responses struct {
					Cached int `json:"cached_tokens"`
				} `json:"input_tokens_details"`
			} `json:"usage"`
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &response) != nil {
			t.Fatalf("%d %s", w.Code, w.Body.String())
		}
		return response.Usage.Chat.Cached + response.Usage.Responses.Cached
	}
	chat := func(messages, extra string) int {
		t.Helper()
		return send("chat/completions", `{"model":"tiny","messages":[`+messages+`]`+extra+`}`)
	}
	const hello = `{"role":"user","content":"hello"}`
	const follow = hello + `,{"role":"assistant","content":"OK"},{"role":"user","content":"next"}`
	if got := chat(hello, ""); got != 0 {
		t.Fatal(got)
	}
	if got := chat(follow, ""); got < 63 {
		t.Fatalf("keyless follow-up reused %d", got)
	}
	const key = `,"prompt_cache_key":"session-a"`
	if got := chat(follow, key); got != 0 {
		t.Fatalf("cross-key hit %d", got)
	}
	if got := chat(follow, key); got < 63 {
		t.Fatalf("retry hit %d", got)
	}
	const explicit = key + `,"prompt_cache_options":{"mode":"explicit","ttl":"30m"}`
	if got := chat(follow, explicit); got != 0 {
		t.Fatalf("unmarked explicit hit %d", got)
	}
	const start = `{"role":"user","content":[{"type":"text","text":"hello","prompt_cache_breakpoint":{"mode":"explicit"}},{"type":"text","text":"`
	if got := chat(start+`one"}]}`, explicit); got != 0 {
		t.Fatal(got)
	}
	shared := chat(start+`two"}]}`, explicit)
	if shared < 1 || shared >= 63 {
		t.Fatalf("explicit cache hit %d", shared)
	}
	const resp = `{"model":"tiny","input":"hello","prompt_cache_key":"responses"}`
	if got := send("responses", resp); got != 0 {
		t.Fatal(got)
	}
	if got := chat(start+`three"}]}`, explicit); got != shared {
		t.Fatalf("returning to chat reused %d, want %d", got, shared)
	}
	if got := send("responses", resp); got != 63 {
		t.Fatalf("Responses retry hit %d", got)
	}
	// An agent can mark its project context before the question and
	// edit the question on a later request without supplying a cache key.
	edit := func(project, question string) int {
		t.Helper()
		return send("responses", `{"model":"tiny","prompt_cache_options":{"mode":"explicit","ttl":"30m"},
			"input":[{"role":"user","content":[
				{"type":"input_text","text":"`+project+`","prompt_cache_breakpoint":{"mode":"explicit"}},
				{"type":"input_text","text":"`+question+`"}]}]}`)
	}
	if got := edit("hello", "one"); got != 0 {
		t.Fatalf("unexpected initial project cache hit %d", got)
	}
	if got := edit("hello", "two"); got < 1 || got >= 63 {
		t.Fatalf("Responses edited question reused %d", got)
	}
	if got := edit("changed", "two"); got != 0 {
		t.Fatalf("restored stale recurrent state for a changed project, reused %d", got)
	}
}

// Both OpenAI handlers must reach the token constraints, including when the
// tiny fixture would otherwise return the same unstructured "OK" every time.
func TestStructuredAPI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	h := handler("tiny", &local.Completer{Model: "tiny", Engine: e})
	const chat = `"model":"tiny","messages":[{"role":"user","content":"go"}]`
	const response = `"model":"tiny","input":"go"`
	const schema = `{"type":"object","properties":{"tag":{"enum":["done"]}},"additionalProperties":false,"required":["tag"]}`
	const params = `{"type":"object","additionalProperties":false}`
	for _, tc := range []struct{ name, path, body, contains string }{
		{"chat JSON", "chat/completions", "{" + chat + `,"response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":` + schema + `}}}`, "done"},
		{"response JSON", "responses", "{" + response + `,"text":{"format":{"type":"json_schema","name":"result","strict":true,"schema":` + schema + `}}}`, "done"},
		{"chat tool", "chat/completions", "{" + chat + `,"tools":[{"type":"function","function":{"name":"ping","parameters":` + params + `,"strict":true}}],"tool_choice":"required"}`, `"name":"ping"`},
		{"response tool", "responses", "{" + response + `,"tools":[{"type":"function","name":"ping","parameters":` + params + `,"strict":true}],"tool_choice":"required"}`, `"name":"ping"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest("POST", "/v1/"+tc.path, strings.NewReader(tc.body))
			r.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			h.ServeHTTP(w, r)
			if w.Code != 200 || !json.Valid(w.Body.Bytes()) || !strings.Contains(w.Body.String(), tc.contains) {
				t.Fatalf("got %d %s", w.Code, w.Body.String())
			}
		})
	}
}
