//go:build ignore

// Read glimmer-turbo's fixed benchmark as data. Do not import or execute
// the upstream Python or build llama.cpp. Only the long prompt needs Git.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const (
	turbo  = "https://raw.githubusercontent.com/NevermindNilas/glimmer-turbo/3e5dfe8808c09177b22c5d15e392531f2af3c576/"
	llama  = "https://raw.githubusercontent.com/ggml-org/llama.cpp/e922afc6eaafefa3aafe1ef5a806643171b46841/"
	source = "src/llama-kv-cache.cpp"
)

func fetch(url, digest string) []byte {
	client := http.Client{Timeout: time.Minute}
	r, err := client.Get(url)
	if err != nil {
		log.Fatal(err)
	}
	defer r.Body.Close()
	data, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil || r.StatusCode != http.StatusOK || fmt.Sprintf("%x", sha256.Sum256(data)) != digest {
		log.Fatalf("cannot verify %s (%s, %v)", url, r.Status, err)
	}
	return data
}

func longInput(base, patch []byte) ([]byte, error) {
	dir, err := os.MkdirTemp("", "wingman-bench-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, source)
	if err := os.Mkdir(filepath.Dir(path), 0700); err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, base, 0600); err != nil {
		return nil, err
	}
	cmd := exec.Command("git", "apply", "--no-index", "--include="+source, "-")
	cmd.Dir, cmd.Stdin, cmd.Stderr = dir, bytes.NewReader(patch), os.Stderr
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	return os.ReadFile(path)
}

func main() {
	bench := string(fetch(turbo+"bench/bench.py", "487747b77e02ec0738a3b8059b4689fd8a4f34aa3dca4348ae4011ec36bb4dde"))
	base := fetch(llama+source, "dccd25e5831c14c8b025f97eab078a1b558f4a74af1b8de1701fab93d74ecce9")
	patch := fetch(turbo+"patches/glimmer-turbo.patch", "8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43")
	file, err := longInput(base, patch)
	if err != nil {
		log.Fatal(err)
	}
	if fmt.Sprintf("%x", sha256.Sum256(file)) != "2a3ced846a16507fb2e95734f1f36440045db99e60ce87c910cc22e2630ecda9" {
		log.Fatal("unexpected long prompt source")
	}
	// This pinned Python dictionary uses JSON-compatible string literals
	// with just two substitutions. Keep the original order for the sweep.
	_, code, _ := strings.Cut(bench, "CODE = '''")
	code, _, _ = strings.Cut(code, "'''")
	_, body, _ := strings.Cut(bench, "PROMPTS = {\n")
	body, _, _ = strings.Cut(body, "\n}")
	escaped := func(s string) string {
		b, _ := json.Marshal(s)
		return string(b[1 : len(b)-1])
	}
	var prompts []map[string]string
	for _, line := range strings.Split(body, "\n") {
		key, literal, _ := strings.Cut(strings.TrimSuffix(strings.TrimSpace(line), ","), ": ")
		literal = strings.TrimPrefix(literal, "lambda: ")
		literal = strings.Replace(literal, "\" + CODE + \"", escaped(code), 1)
		literal = strings.Replace(literal, "\" + source(\""+source+"\", 90000) + \"", escaped(string(file[:90000])), 1)
		var name, text string
		if json.Unmarshal([]byte(key), &name) != nil || json.Unmarshal([]byte(literal), &text) != nil {
			log.Fatal("unexpected prompt format")
		}
		prompts = append(prompts, map[string]string{"name": name, "text": text})
	}
	if err := json.NewEncoder(os.Stdout).Encode(prompts); err != nil {
		log.Fatal(err)
	}
}
