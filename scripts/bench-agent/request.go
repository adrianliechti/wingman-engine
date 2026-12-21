package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

type object = map[string]any

// Pin both the question and the order of the source files across builds.
//
//go:embed sources.json
var sources []byte

type corpus struct {
	Commit   string
	Question string
	Paths    string `json:"paths_go_sha256"`
	Cases    map[string]struct {
		Files []string `json:"source_files"`
		Hash  string   `json:"message_sha256"`
	}
}

func digest(data string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(data))) }

func (c corpus) file(name string) (string, error) {
	data, err := exec.Command("git", "cat-file", "blob", c.Commit+":"+name).Output()
	if err != nil {
		return "", fmt.Errorf("read %s from %s: %w", name, c.Commit, err)
	}
	return string(data), nil
}

// Only this file can be returned to the model. Never interpret a tool
// argument as a filesystem path.
func (c corpus) result() (string, error) {
	data, _ := os.ReadFile("paths.go")
	text := string(data)
	if digest(text) != c.Paths {
		var err error
		if text, err = c.file("paths.go"); err != nil {
			return "", err
		}
		if digest(text) != c.Paths {
			return "", errors.New("paths.go hash differs from the benchmark")
		}
	}
	var lines strings.Builder
	for i, line := range strings.Split(strings.TrimSuffix(text, "\n"), "\n") {
		if i > 0 {
			lines.WriteByte('\n')
		}
		fmt.Fprintf(&lines, "%d\t%s", i+1, line)
	}
	return lines.String(), nil
}

// An already prepared request can run on a machine without Git history.
func (c corpus) message(size, existing string) (string, error) {
	entry, ok := c.Cases[size]
	if !ok {
		return "", fmt.Errorf("unknown prompt size %q", size)
	}
	if digest(existing) == entry.Hash {
		return existing, nil
	}
	var text strings.Builder
	text.WriteString("Source files from the Wingman Engine checkout follow.\n")
	for _, name := range entry.Files {
		src, err := c.file(name)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&text, "\n--- %s ---\n%s\n", name, strings.TrimRight(src, " \t\r\n"))
	}
	text.WriteString("\nQuestion\n" + c.Question)
	if digest(text.String()) != entry.Hash {
		return "", fmt.Errorf("failed to reconstruct the %s prompt", size)
	}
	return text.String(), nil
}

// Capture the installed agent's request on loopback. The temporary
// home and workspace keep private configuration and project files out.
// Return an error before the agent can receive any model output.
func capture(ctx context.Context) ([]byte, error) {
	root, err := os.MkdirTemp("", "wingman-bench-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(root)
	work := filepath.Join(root, "wingman-engine")
	if err := os.Mkdir(work, 0700); err != nil {
		return nil, err
	}
	request := make(chan []byte, 1)
	listener := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodGet {
			fmt.Fprint(w, `{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model","context_window":262144}]}`)
			return
		}
		if r.Method == http.MethodPost && r.URL.Path == "/v1/responses" {
			if data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 4<<20)); err == nil {
				select {
				case request <- data:
				default:
				}
			}
		}
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"Benchmark request captured locally"}}`)
	}))
	defer listener.Close()
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "wingman", "exec", "--model", "qwen4-35b-a3b", "--effort", "none", "--ephemeral", "WINGMAN_BENCHMARK_QUESTION")
	cmd.Dir = work
	cmd.Env = []string{"PATH=" + os.Getenv("PATH"), "HOME=" + root, "WINGMAN_HOME=" + filepath.Join(root, ".wingman"),
		"USER=benchmark", "LANG=en_US.UTF-8", "TERM=dumb", "OPENAI_API_KEY=local", "OPENAI_BASE_URL=" + listener.URL + "/v1"}
	if err = cmd.Run(); err != nil {
		var exit *exec.ExitError
		if !errors.As(err, &exit) {
			return nil, err
		}
	}
	select {
	case data := <-request:
		// The agent includes its temporary paths in the prompt. Use stable
		// names so repeated runs on this host have the same token count.
		real, err := filepath.EvalSymlinks(root)
		if err != nil {
			return nil, err
		}
		return normalize(data, root, real)
	default:
		return nil, errors.New("no Responses request from Wingman Agent, check wingman on PATH or use -template")
	}
}

func normalize(data []byte, root, real string) ([]byte, error) {
	var body object
	if err := json.Unmarshal(data, &body); err != nil {
		return nil, err
	}
	paths := strings.NewReplacer(filepath.Join(real, "wingman-engine"), "/workspace/wingman-engine",
		filepath.Join(root, "wingman-engine"), "/workspace/wingman-engine",
		real, "/home/benchmark", root, "/home/benchmark")
	memory := regexp.MustCompile(`/home/benchmark/\.wingman/projects/[^/]+/memory`)
	temp := regexp.MustCompile(`/wingman-session-[0-9]+`)
	in, _ := body["input"].([]any)
	for _, item := range in {
		msg, _ := item.(object)
		parts, _ := msg["content"].([]any)
		for _, v := range parts {
			part, _ := v.(object)
			if text, ok := part["text"].(string); ok {
				text = memory.ReplaceAllString(paths.Replace(text), "/home/benchmark/.wingman/projects/workspace_wingman-engine/memory")
				part["text"] = temp.ReplaceAllString(text, "/wingman-session-1000000000")
			}
		}
	}
	return json.Marshal(body)
}

func template(ctx context.Context, path string) ([]byte, error) {
	switch path {
	case "":
		return capture(ctx)
	case "-":
		return io.ReadAll(os.Stdin)
	default:
		return os.ReadFile(path)
	}
}

func prepare(data []byte, c corpus, size string, readOnly bool) (object, error) {
	var body object
	if err := json.Unmarshal(data, &body); err != nil {
		return nil, err
	}
	in, _ := body["input"].([]any)
	if len(in) == 0 {
		return nil, errors.New("missing input messages")
	}
	last, _ := in[len(in)-1].(object)
	if last["role"] != "user" {
		return nil, errors.New("expected a final user message")
	}
	parts, _ := last["content"].([]any)
	var prev string
	if len(parts) == 1 {
		part, _ := parts[0].(object)
		prev, _ = part["text"].(string)
	}
	text, err := c.message(size, prev)
	if err != nil {
		return nil, err
	}
	last["content"] = []any{object{"type": "input_text", "text": text}}
	tools, _ := body["tools"].([]any)
	var reads []any
	for _, item := range tools {
		if t, _ := item.(object); t["name"] == "read" && t["type"] == "function" {
			reads = append(reads, item)
		}
	}
	if len(reads) != 1 {
		return nil, errors.New("expected one read tool definition")
	}
	if readOnly {
		body["tools"] = reads
	}
	delete(body, "prompt_cache_key")
	body["model"], body["stream"], body["store"] = "qwen", true, false
	body["temperature"], body["max_output_tokens"] = 0, 768
	body["reasoning"] = object{"effort": "none"}
	return body, nil
}
