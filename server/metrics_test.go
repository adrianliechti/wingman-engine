package main

import (
	"context"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/server/local"
)

func TestMetrics(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	api := handler("tiny", &local.Completer{Engine: e, Model: "tiny"})
	request := func(method, path, body string, want int) *httptest.ResponseRecorder {
		t.Helper()
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		api.ServeHTTP(w, r)
		if w.Code != want {
			t.Fatalf("%s %s: got %d %s", method, path, w.Code, w.Body.String())
		}
		return w
	}
	request(http.MethodGet, "/metrics", "", 404)
	api = withMetrics(api, e)
	request(http.MethodPost, "/metrics", "", 405)
	if w := request(http.MethodHead, "/metrics", "", 200); w.Body.Len() != 0 {
		t.Fatal("unexpected HEAD body")
	}
	request(http.MethodGet, "/v1/models", "", 200)
	const chat = `{"model":"tiny","prompt_cache_key":"private-key","messages":[{"role":"user","content":"private-prompt"}]}`
	request(http.MethodPost, "/v1/chat/completions", chat, 200)
	for range 2 {
		w := request(http.MethodGet, "/metrics", "", 200)
		if !strings.Contains(w.Header().Get("Content-Type"), "text/plain; version=0.0.4") || w.Header().Get("Cache-Control") != "no-store" {
			t.Fatal(w.Header())
		}
		got := w.Body.String()
		if strings.Contains(got, "private-") || strings.Contains(got, "tiny") {
			t.Fatal("metrics exposed request data")
		}
		for _, line := range []string{
			"# TYPE wingman_engine_requests_total counter",
			"wingman_engine_requests_total 1",
			"wingman_engine_requests_completed_total 1",
			"wingman_engine_output_tokens_total 3",
			"# TYPE wingman_engine_requests_running gauge",
			"wingman_engine_requests_running 0",
			"# TYPE wingman_engine_time_to_first_token_seconds histogram",
			`wingman_engine_time_to_first_token_seconds_bucket{le="+Inf"} 1`,
			"wingman_engine_request_duration_seconds_count 1",
			"wingman_engine_queue_duration_seconds_count 1",
		} {
			if !strings.Contains(got, line+"\n") {
				t.Errorf("missing %q", line)
			}
		}
	}
	// A serial iterator holds the executor slot while its consumer is
	// paused. A scrape must still return a live snapshot.
	next, stop := iter.Pull2(e.Generate(context.Background(), engine.Request{Prompt: "private-text", MaxTokens: 3}))
	defer stop()
	if _, err, ok := next(); !ok || err != nil {
		t.Fatal(err)
	}
	w := request(http.MethodGet, "/metrics", "", 200)
	if !strings.Contains(w.Body.String(), "wingman_engine_requests_running 1\n") {
		t.Fatal("missing active request")
	}
	stop()
}

func TestMetricsCaches(t *testing.T) {
	var out strings.Builder
	writeMetrics(&out, engine.Metrics{
		SharedTokens: 23, SharedKVBytes: 65536,
		ExpertCache: engine.ExpertCacheStats{WeightBytes: 8192, DeviceBytes: 4096, UploadBytes: 12288, Hits: 7, Misses: 12},
	})
	for _, line := range []string{
		"shared_tokens_total 23",
		"shared_kv_bytes_total 65536",
		"expert_weight_bytes 8192",
		"expert_device_bytes 4096",
		"expert_upload_bytes_total 12288",
		"expert_cache_hits_total 7",
		"expert_cache_misses_total 12",
	} {
		if !strings.Contains(out.String(), "\nwingman_engine_"+line+"\n") {
			t.Errorf("missing %q", line)
		}
	}
}
