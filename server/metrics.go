package main

import (
	"fmt"
	"io"
	"net/http"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
)

func withMetrics(next http.Handler, e *engine.Engine) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			next.ServeHTTP(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		if r.Method == http.MethodGet {
			writeMetrics(w, e.Metrics())
		}
	})
}

// Prometheus text format. All names and help strings are constants.
// The only labels are the fixed upper bounds of histogram buckets.
func writeMetrics(w io.Writer, m engine.Metrics) {
	var out strings.Builder
	header := func(kind, name, help string) string {
		key := "wingman_engine_" + name
		fmt.Fprintf(&out, "# HELP %s %s\n# TYPE %s %s\n", key, help, key, kind)
		return key
	}
	counter := func(name, help string, v uint64) {
		key := header("counter", name+"_total", help)
		fmt.Fprintf(&out, "%s %d\n", key, v)
	}
	gauge := func(name, help string, v int64) {
		key := header("gauge", name, help)
		fmt.Fprintf(&out, "%s %d\n", key, v)
	}
	histogram := func(name, help string, h engine.DurationHistogram) {
		key := header("histogram", name+"_seconds", help)
		for _, b := range h.Buckets {
			fmt.Fprintf(&out, "%s_bucket{le=\"%g\"} %d\n", key, b.UpperBound.Seconds(), b.Count)
		}
		fmt.Fprintf(&out, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %g\n%s_count %d\n", key, h.Count, key, h.Total.Seconds(), key, h.Count)
	}

	counter("requests", "Generation iterators started.", m.Requests)
	counter("requests_completed", "Generations that delivered a terminal usage chunk.", m.Completed)
	counter("requests_canceled", "Canceled, timed-out or abandoned generations.", m.Canceled)
	counter("requests_failed", "Generation errors excluding cancellations.", m.Failed)
	gauge("requests_running", "Active generations including readers between tokens.", int64(m.Active))
	gauge("requests_queued", "Generations waiting for their first executor turn.", int64(m.Queued))

	counter("input_tokens", "Input tokens in completed prefills, including reused tokens.", m.InputTokens)
	counter("cached_tokens", "Input tokens restored from memory or disk.", m.CachedTokens)
	counter("shared_tokens", "Cached input tokens reused from another key.", m.SharedTokens)
	counter("shared_kv_bytes", "CUDA KV bytes mapped from other keys across completed prefills.", m.SharedKVBytes)
	counter("cache_write_tokens", "New input tokens through cache boundaries.", m.CacheWriteTokens)
	counter("output_tokens", "Generated target tokens including hidden and stop tokens.", m.OutputTokens)
	counter("decode_batches", "Successful multi-session decode submissions.", m.DecodeBatches)
	counter("batched_tokens", "Target token rows in multi-session decode submissions.", m.BatchedTokens)
	counter("cuda_graph_replays", "Replays of captured CUDA decode graphs.", m.CUDAGraphReplays)
	counter("draft_tokens", "Speculative tokens proposed.", m.ProposedTokens)
	counter("draft_tokens_accepted", "Speculative tokens accepted.", m.AcceptedTokens)
	counter("speculative_verifications", "Target verification calls.", m.Verifications)

	counter("session_cache_evictions", "Histories discarded under idle cache or allocation pressure.", m.CacheEvictions)
	counter("session_cache_expirations", "Expired in-memory histories discarded.", m.CacheExpirations)
	gauge("session_cache_idle_sessions", "Idle histories charged to the memory budget.", int64(m.IdleSessions))
	gauge("session_cache_idle_bytes", "Estimated bytes charged to the idle memory budget.", m.IdleSessionBytes)
	gauge("active_session_bytes", "Estimated active history bytes measured at prefill completion.", m.ActiveSessionBytes)
	counter("session_disk_read_bytes", "Bytes restored from disk snapshots.", m.DiskReadBytes)
	counter("session_disk_write_bytes", "Bytes persisted to disk snapshots.", m.DiskWriteBytes)

	gauge("expert_weight_bytes", "Routed expert weight bytes at the selected precision.", m.ExpertCache.WeightBytes)
	gauge("expert_device_bytes", "GPU bytes allocated for routed expert weights, including staging.", m.ExpertCache.DeviceBytes)
	counter("expert_upload_bytes", "Routed expert weight bytes uploaded on demand.", uint64(m.ExpertCache.UploadBytes))
	counter("expert_cache_hits", "Distinct routed experts already staged per layer and batch.", uint64(m.ExpertCache.Hits))
	counter("expert_cache_misses", "Distinct routed experts requiring uploads per layer and batch.", uint64(m.ExpertCache.Misses))

	histogram("queue_duration", "Seconds to first executor turn or exit while queued.", m.QueueTime)
	histogram("time_to_first_token", "Seconds to first sampled target token, including queue time.", m.TimeToFirstToken)
	histogram("request_duration", "Seconds from iteration start through completion, including reader waits.", m.RequestTime)
	io.WriteString(w, out.String())
}
