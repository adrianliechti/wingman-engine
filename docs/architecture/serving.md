# Concurrent generation and metrics

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

The [server](../server.md) keeps a model open for multiple requests. Configure parallelism to share its weights and give each active generation its own state.

[Concurrent generation](#concurrent-generation) · [Measure concurrent generation](#measure-concurrent-generation) · [Generation metrics](#generation-metrics)

## Concurrent generation

Use `-parallel 2` (`Options.Parallel` in Go) to let two independent text generations take turns on the same CPU, Metal or CUDA executor. The default is one active generation. Each active request needs its own decoder history. The model weights and temporary workspace stay shared.

```sh
task server REPO=Qwen/Qwen4-35B-A3B CONTEXT=4096 -- -parallel 2 -session-cache-mib 1024
```

The server queues excess requests. A nonempty `prompt_cache_key` serializes turns for that conversation while unrelated keys can proceed. Requests without a key can run together with independent histories. Use distinct keys for agents and reviews that need reliable follow-up cache hits.

Each request renders and tokenizes its prompt, compiles schemas and hashes images before it takes the executor, so long or rejected prompts do not pause other readers. The scheduler releases the executor after each output token, including hidden reasoning. A slow reader keeps its active slot while other admitted requests make progress. Cancel unused requests or break out of the Go iterator to release the slot. Closing the engine rejects queued requests and waits for active iterators to return.

On Metal and CUDA, ordinary text generations can decode together. Each submission groups up to eight ready sessions, limited by the backend batch size. Requests join or leave between tokens. The GPU shares projection and expert work while each row keeps its own position, attention and recurrent history. The terminal Go chunk reports `BatchedTokens` for decode steps that actually ran in a group. The first token comes from prefill. CPU generation, speculative decoding, device-side sampling, media requests and expert offloading use individual turns.

Long text prompts yield after one native GPU batch or 128 tokens on CPU. With multiple active requests, CUDA caps its turn at 512 tokens. Set `-prefill-quantum 256` (`Options.PrefillQuantum`) to use a fixed upper bound with `-parallel` greater than one. Smaller values shorten pauses for other readers and can slow down prompt processing. Changing the batch size can affect rounding and token selection. Prompts containing media stay intact to preserve attention across image patches.

## Measure concurrent generation

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=metal CONTEXT=4096 CLIENTS=4 PARALLEL=4 \
  EXPERT_GROUP_SIZE=64 KV_BITS=8 GENERATE=32 RUNS=3
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 CLIENTS=4 PARALLEL=4 \
  EXPERT_GROUP_SIZE=32 KV_BITS=32 GENERATE=48 RUNS=3
```

[This benchmark](../../serving_bench_test.go) releases `CLIENTS` requests together. It first serves them one at a time, then admits up to `PARALLEL` at once. Set `CLIENTS` higher than `PARALLEL` to include queued work. Each client gets the same numbered city-list prompt on every run and a fresh cache key. Each engine warms up with a separate prompt. All runs must match the first serial run’s greedy token IDs and finish reason for each client.

Output tokens/s includes queueing, prefill and decoding through the last completion. `all_first_ms` measures how long it takes for every client to sample its first token. The task reports medians across runs and sums generated tokens and batched decode steps. The first token comes from prefill and is excluded from the step count. Model loading, warmup and HTTP overhead are outside the timing. Use `KV_BITS=8 PAGED_KV=1` to test paged INT8 KV or `PREFILL_QUANTUM=16` to split the parallel prefill turns.

See [Qwen4 concurrent generation](../models/qwen-4.md#concurrent-generation) for throughput, latency and scheduling results. Use [paged KV memory](kv-cache.md#paged-kv-memory) to limit resident memory per session.

## Generation metrics

Add `-metrics` to the text generation server to expose Prometheus text at `GET /metrics` on the same listener. This route is disabled by default. It has no authentication. Keep the listener on a trusted network.

```sh
task server REPO=Qwen/Qwen4-35B-A3B CONTEXT=4096 -- -parallel 2 -session-cache-mib 1024 -metrics
```

In a second terminal, run `curl -fsS http://127.0.0.1:8080/metrics`. Embedded Go callers can read `e.Metrics()` during generation or after `Close`. The snapshot covers one engine and contains no prompts, cache keys or client identifiers.

| Metric family under `wingman_engine_` | What it measures |
| --- | --- |
| `requests_queued`, `requests_running` | Iterators waiting for their first executor turn and active requests, including paused readers |
| `requests_total`, `requests_completed_total`, `requests_canceled_total`, `requests_failed_total` | Started requests and their outcomes. Breaking the iterator before its terminal chunk counts as cancellation |
| `queue_duration_seconds`, `time_to_first_token_seconds`, `request_duration_seconds` | Histograms from iterator start until first admission or queue exit, first sampled target token (including hidden reasoning), and iterator exit including reader waits |
| `input_tokens_total`, `cached_tokens_total`, `cache_write_tokens_total`, `output_tokens_total` | Completed prompt counts and generated target tokens, including hidden and stop tokens |
| `shared_tokens_total`, `shared_kv_bytes_total` | Tokens reused across keys (included in `cached_tokens_total`) and cumulative CUDA KV page bytes mapped across keys at prefill. Each reuse counts again |
| `decode_batches_total`, `batched_tokens_total` | Successful multi-session submissions and the number of token rows in them |
| `active_session_bytes`, `session_cache_idle_bytes` | Estimated history bytes at prompt completion and bytes charged to the idle cache. Each session counts its full mapped pages. These exclude shared weights and workspace |
| `session_cache_evictions_total`, `session_cache_expirations_total` | Histories discarded under memory pressure and histories discarded after expiration |
| `expert_weight_bytes`, `expert_device_bytes` | Size of all routed expert weights at the chosen precision and GPU bytes allocated for them, including staging |
| `expert_upload_bytes_total`, `expert_cache_hits_total`, `expert_cache_misses_total` | On-demand GPU transfers and cache lookups during offload. Each layer counts a selected expert once per batch |

The endpoint also reports disk snapshot reads and writes in bytes, CUDA graph replays, draft proposals, accepted draft tokens and verification calls.
