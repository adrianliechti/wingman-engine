package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestPrepare(t *testing.T) {
	// A prepared request must also work in deployments with no Git checkout.
	var c corpus
	if err := json.Unmarshal(sources, &c); err != nil {
		t.Fatal(err)
	}
	entry := c.Cases["small"]
	entry.Hash = digest("pinned prompt")
	c.Cases["small"] = entry
	raw := []byte(`{"prompt_cache_key":"key","input":[
		{"role":"user","content":[{"text":"/private/tmp/bench/wingman-engine /tmp/bench/.wingman/projects/slug/memory /tmp/wingman-session-4258"}]},
		{"role":"user","content":[{"text":"pinned prompt"}]}],
		"tools":[{"type":"function","name":"read"},{"type":"function","name":"edit"}]}`)
	data, err := normalize(raw, "/tmp/bench", "/private/tmp/bench")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(data, []byte("/workspace/wingman-engine /home/benchmark/.wingman/projects/workspace_wingman-engine/memory /tmp/wingman-session-1000000000")) {
		t.Error("temporary paths were not normalized")
	}
	for _, readOnly := range []bool{false, true} {
		req, err := prepare(data, c, "small", readOnly)
		if err != nil {
			t.Fatal(err)
		}
		if req["prompt_cache_key"] != nil || req["stream"] != true || req["temperature"] != 0 || req["model"] != "qwen" {
			t.Fatal("unexpected generation settings")
		}
		tools := req["tools"].([]any)
		if tools[0].(object)["name"] != "read" || (len(tools) == 1) != readOnly {
			t.Error("unexpected tool schema")
		}
	}
	for _, invalid := range []string{"{}", `{"input":[null]}`, strings.Replace(string(raw), `"read"`, `"edit"`, 1)} {
		if _, err := prepare([]byte(invalid), c, "small", false); err == nil {
			t.Error("accepted malformed template")
		}
	}
}

func TestReplay(t *testing.T) {
	const answer = "WINGMAN_MODELS WINGMAN_HOME affine-q4-bf16-ls-v3"
	for _, name := range []string{"valid", "wrong path", "wrong tool", "extra argument", "second call", "missing call",
		"incomplete", "changed call", "warm start", "missed prefix", "cached file", "bad answer", "changed retry", "partial retry"} {
		t.Run(name, func(t *testing.T) {
			attempt := 0
			var followUp []byte
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempt++
				data, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				send := func(v object) {
					b, err := json.Marshal(v)
					if err != nil {
						t.Error(err)
					}
					fmt.Fprintf(w, "data: %s\n\n", b)
				}
				input, cached := 20, 0
				var calls []call
				if attempt == 1 {
					c := call{"function_call", "read", "id", `{"file_path":"paths.go"}`}
					switch name {
					case "wrong path":
						c.Arguments = `{"file_path":"../paths.go"}`
					case "wrong tool":
						c.Name = "write"
					case "extra argument":
						c.Arguments = `{"file_path":"paths.go","other":"foo"}`
					case "warm start":
						cached = 1
					}
					if name != "missing call" {
						send(object{"type": "response.output_item.done", "item": c})
					}
					if name == "incomplete" {
						return
					}
					if name == "changed call" {
						c.ID = "other"
					}
					calls = append(calls, c)
					if name == "second call" {
						send(object{"type": "response.output_item.done", "item": c})
						calls = append(calls, c)
					}
				} else {
					text := answer
					input, cached = 35, 21
					if attempt == 2 {
						if !bytes.Contains(data, []byte(`"output":"1\tpackage engine"`)) || !bytes.Contains(data, []byte(`"call_id":"id"`)) {
							t.Error("missing fixed result or call ID")
						}
						followUp = data
						if name == "missed prefix" {
							cached = 0
						}
						if name == "cached file" {
							cached = input
						}
						if name == "bad answer" {
							text = "wrong"
						}
					} else {
						if !bytes.Equal(followUp, data) {
							t.Error("retry changed the request")
						}
						cached = input
						if name == "changed retry" {
							text += "!"
						}
						if name == "partial retry" {
							cached--
						}
					}
					send(object{"type": "response.output_text.delta", "delta": text})
				}
				send(object{"type": "response.completed", "response": object{"output": calls, "usage": object{
					"input_tokens": input, "output_tokens": 4, "input_tokens_details": object{"cached_tokens": cached},
				}}})
			}))
			body := object{"input": []any{"question"}, "tools": []any{"read"}}
			report, err := replay(context.Background(), server.URL, body, "1\tpackage engine", time.Now())
			server.Close()
			if name != "valid" {
				if err == nil {
					t.Error("expected replay error")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if attempt != 3 || report["request_sha256"] != digest(`{"input":["question"],"tools":["read"]}`) ||
				report["answer_sha256"] != digest(answer) || report["input_tokens"] != 20 ||
				report["retry_cached"] != 35 || report["read_seconds"].(float64) <= 0 {
				t.Errorf("unexpected report %v", report)
			}
		})
	}
}
