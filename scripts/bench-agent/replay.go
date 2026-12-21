package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"
)

type call struct {
	Type      string `json:"type"`
	Name      string `json:"name"`
	ID        string `json:"call_id"`
	Arguments string `json:"arguments"`
}

func (c call) readsPaths() bool {
	var args map[string]string
	if c.Type != "function_call" || c.Name != "read" || c.ID == "" || json.Unmarshal([]byte(c.Arguments), &args) != nil || len(args) != 1 {
		return false
	}
	path := args["file_path"]
	return path == "paths.go" || path == "./paths.go" || path == "/workspace/wingman-engine/paths.go"
}

type turn struct {
	input, cached, output int
	started               time.Time
	read, first, total    time.Duration
	text, requestHash     string
	calls                 []call
}

type event struct {
	Type     string
	Item     call
	Delta    json.RawMessage
	Response struct {
		Output []call
		Usage  struct {
			Input   int `json:"input_tokens"`
			Output  int `json:"output_tokens"`
			Details struct {
				Cached *int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
		}
	}
}

// Use a fresh connection for each turn. Time receipt of the complete
// function call, including its arguments, before decoding the event.
func stream(ctx context.Context, endpoint string, body object) (turn, error) {
	var t turn
	data, err := json.Marshal(body)
	if err != nil {
		return t, err
	}
	t.requestHash = digest(string(data))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(data))
	if err != nil {
		return t, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Close = true
	client := &http.Client{
		Timeout:       90 * time.Minute,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	t.started = time.Now()
	res, err := client.Do(req)
	if err != nil {
		return t, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return t, fmt.Errorf("responses endpoint returned %s", res.Status)
	}
	scan := bufio.NewScanner(res.Body)
	scan.Buffer(nil, 4<<20)
	var answer strings.Builder
	for scan.Scan() {
		elapsed := time.Since(t.started)
		line, ok := strings.CutPrefix(scan.Text(), "data:")
		if !ok {
			continue
		}
		if strings.TrimSpace(line) == "[DONE]" {
			break
		}
		var e event
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			return t, err
		}
		switch e.Type {
		case "response.output_item.done":
			if e.Item.Type == "function_call" {
				t.calls = append(t.calls, e.Item)
				t.read = elapsed
			}
		case "response.output_text.delta":
			var text string
			if err := json.Unmarshal(e.Delta, &text); err != nil {
				return t, err
			}
			if t.first == 0 && text != "" {
				t.first = elapsed
			}
			answer.WriteString(text)
		case "error", "response.failed", "response.incomplete":
			return t, fmt.Errorf("unsuccessful stream event %s", e.Type)
		case "response.completed":
			usage := e.Response.Usage
			if usage.Input <= 0 || usage.Output <= 0 || usage.Details.Cached == nil || *usage.Details.Cached < 0 || *usage.Details.Cached > usage.Input {
				return t, errors.New("invalid input, output or cache usage")
			}
			t.input, t.output, t.cached = usage.Input, usage.Output, *usage.Details.Cached
			t.total, t.text = elapsed, answer.String()
			n := 0
			for _, item := range e.Response.Output {
				if item.Type == "function_call" {
					if n >= len(t.calls) || item != t.calls[n] {
						return t, errors.New("tool call differs from the stream")
					}
					n++
				}
			}
			if n != len(t.calls) {
				return t, errors.New("missing tool call in completed response")
			}
			return t, nil
		}
	}
	if err := scan.Err(); err != nil {
		return t, err
	}
	return t, errors.New("stream ended before response.completed")
}

func replay(ctx context.Context, endpoint string, body object, file string, launch time.Time) (object, error) {
	first, err := stream(ctx, endpoint, body)
	if err != nil {
		return nil, err
	}
	if first.cached != 0 || len(first.calls) != 1 || !first.calls[0].readsPaths() {
		return nil, errors.New("expected an empty cache and exactly one read of paths.go")
	}
	fmt.Fprintf(os.Stderr, "First read in %.3f s for %d input tokens\n", first.read.Seconds(), first.input)
	c := first.calls[0]
	body["input"] = append(body["input"].([]any), c, object{"type": "function_call_output", "call_id": c.ID, "output": file})
	second, err := stream(ctx, endpoint, body)
	if err != nil {
		return nil, err
	}
	if len(second.calls) != 0 || second.cached < first.input || second.cached >= second.input || second.first == 0 {
		return nil, errors.New("expected a cached follow-up with a text answer")
	}
	for _, want := range []string{"WINGMAN_MODELS", "WINGMAN_HOME", "affine-q4-bf16-ls-v3"} {
		if !strings.Contains(second.text, want) {
			return nil, fmt.Errorf("missing %s in answer", want)
		}
	}
	retry, err := stream(ctx, endpoint, body)
	if err != nil {
		return nil, err
	}
	if len(retry.calls) != 0 || retry.input != second.input || retry.cached != second.input || retry.text != second.text || retry.output != second.output {
		return nil, errors.New("expected an identical answer on a fully cached retry")
	}
	return object{
		"request_sha256": first.requestHash,
		"tools":          len(body["tools"].([]any)), "input_tokens": first.input, "cold_cached_tokens": first.cached,
		"read_seconds": first.read.Seconds(), "launch_to_read_s": first.started.Add(first.read).Sub(launch).Seconds(),
		"file_turn_cached": second.cached, "file_turn_input": second.input,
		"first_text_after_file_s": second.first.Seconds(), "both_turns_s": (first.total + second.total).Seconds(),
		"answer_tokens": second.output, "answer_sha256": digest(second.text),
		"retry_cached": retry.cached, "retry_first_text_ms": retry.first.Seconds() * 1000,
	}, nil
}
