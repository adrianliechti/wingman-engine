# KV cache and prompt reuse

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

The key and value (KV) cache holds attention history. Its precision controls bytes per token. Paging controls when memory becomes resident. Reuse controls which earlier tokens the engine can skip.

[Precision](#precision) · [Paged KV memory](#paged-kv-memory) · [Prompt reuse](#prompt-reuse)

## Precision

**KV precision** is independent of the weights. For NVIDIA ModelOpt Qwen4 and Gemma 4 exports, Wingman accepts a `"NVFP4"` name or a static FP8 object in `kv_cache_scheme`. This metadata leaves the runtime cache at FP32 unless you select another precision. `KV_BITS=8` and `KV_BITS=4` store signed integer codes with one floating-point scale per 32 channels. Recurrent state and the Qwen and Mistral indexers retain their original precision. Muse and Inkling reuse slots for sliding attention. Estimates below cover KV at 4,096 tokens, including scale overhead.

| Model | FP32 (default) | INT8 | INT4 |
| --- | ---: | ---: | ---: |
| Qwen4 | 165 MiB | 50 MiB | 30 MiB |
| Muse, CPU or Metal | 299 MiB | 84.1 MiB | 46.7 MiB |
| Muse, CUDA | 338 MiB | 95.1 MiB | 52.8 MiB |
| Mistral 5 Nano | 80 MiB | 34 MiB | 26 MiB |
| Inkling-2-Mini | 1,216 MiB | 342 MiB | 190 MiB |

`task inspect` estimates the target alone and uses 512 spare sliding rows for Muse. CUDA reserves 1,024 by default. Reducing `WINGMAN_CUDA_BATCH` to 512 gives the CPU and Metal cache sizes in the table. A separate assistant and a [saved window for retries](#prompt-reuse) need additional memory.

See [Qwen4](../models/qwen-4.md#kv-precision) and [Inkling](../models/inkling-2.md#kv-precision) for agreement with FP32 KV.

## Paged KV memory

Use `-paged-kv` (`Options.PagedKV`) in the CLI or server to reserve the context address range and commit physical pages as linear keys, values and predictor history grow. An edit or a new conversation can give back unused suffix pages. Sliding windows, recurrent state, sparse indexes and small buffers keep their ordinary allocations. This option works with FP32, INT8 and INT4 KV and keeps prompt snapshots compatible with unpaged runs.

CPU on Linux and macOS uses demand-paged anonymous memory. Metal binds no-copy views of the live pages. CUDA requires virtual memory management support and maps device allocations at the GPU's minimum granularity. On the GB10 that is 2 MiB per page. Each paged GPU buffer initially holds one page. Attention kernels still see contiguous rows.

For the GB10 measurements, see [paged Qwen4 sessions](../models/qwen-4.md#paged-kv-memory).

## Prompt reuse

Send the full history on each turn. The engine checks the rendered token IDs and the pixels of each image before reusing a prefix. A new or edited image leaves the history before it reusable. By default it keeps one conversation. Changing `prompt_cache_key` replaces that conversation. Omitting the key selects the default conversation.

To switch between coding sessions without replaying each prompt, give the server a memory budget for idle conversations. Use a stable, distinct `prompt_cache_key` for each conversation in Chat or Responses.

```sh
task server REPO=Qwen/Qwen4-35B-A3B CONTEXT=4096 -- -session-cache-mib 1024
```

The budget is **in addition to active sessions**. Each session keeps its own decoder history, checkpoints, token IDs and prompt logits. Switching rebinds the buffers on the same device. The engine discards expired sessions on the next request (default lifetime 30 minutes) and evicts the least recently used idle sessions first. If a session exceeds the budget, switching away discards it. Closing the engine releases all sessions.

When sizing the budget, allow for the configured context, KV precision, predictor and any saved sliding windows. With 4,096 tokens of context and FP32 KV on the Spark, a short conversation used about 661 MiB for Qwen4 INT4 with two MTP proposals and 459 MiB for Muse INT4 with DFlash-2 tree decoding. The budget counts allocated buffers and cache keys. Allocator overhead and runtime bookkeeping are separate.

For an explicit boundary, send `"prompt_cache_options":{"mode":"explicit","ttl":"30m"}` and mark a text content part with `"prompt_cache_breakpoint":{"mode":"explicit"}`. Without a marked part, explicit mode bypasses reuse. The response reports hits under `usage.prompt_tokens_details.cached_tokens` for chat and `usage.input_tokens_details.cached_tokens` for Responses.

In a Qwen4 4-bit API test on the Spark with `-mtp`, the model requested an `inventory` function. Sending its call and the simulated result back with the original messages and tool definition reused 151 of 189 input tokens, with no cache key. An explicit breakpoint on a shared question reused 39 of 49 tokens when the last word changed.

By default the engine can resume a matching extension or restore one saved prompt boundary for a retry or edited response. Muse reserves one prompt batch of spare sliding cache rows, with a minimum of 512. If the next batch would evict history needed for a retry, it makes one in-memory copy of the target and assistant rings. With FP32 KV the target copy costs 195 MiB on Metal and 234 MiB on CUDA at the default batch sizes. DFlash-2 adds 100 MiB and 120 MiB respectively. Short replies need no extra copy.

For edits further back in the conversation, use `-checkpoints 3` (`Options.Checkpoints`) to keep the last three prompt boundaries per session. Add `-checkpoint-interval 2048` (`Options.CheckpointInterval`) to include intermediate boundaries in long text prompts. These count toward the same limit. The engine skips intervals for media prompts and never checkpoints past an explicit marker.

With multiple checkpoints enabled, each boundary copies its logits, recurrent state and live sliding windows to host memory. Linear KV rows stay shared. Allow for the extra copies in the idle budget and for additional prefill time, especially on CUDA. An edit discards later checkpoints. A branch before the oldest usable recurrent state or beyond all retained windows requires replay.

To restore prompts after restarting the server, set a separate disk budget. For example, this allows 2 GiB of snapshots and three in-memory checkpoints per session.

```sh
task server REPO=Qwen/Qwen4-35B-A3B CONTEXT=4096 -- -session-disk-mib 2048 -checkpoints 3
```

Persistence is off by default. `-session-disk-mib` (`Options.SessionDiskBytes` in bytes) enables it under `$WINGMAN_HOME/cache/sessions`. Use `-session-cache-dir` (`Options.SessionCacheDir`) for a different private directory. **Snapshots contain sensitive model state derived from your prompts.** Files are unencrypted and created with mode 0600. Use a trusted local directory. Use explicit mode without a marker to bypass storage and discard a key.

The engine writes the latest complete prompt boundary per key, including the default key, before decoding. A write adds latency and temporarily needs space for a second file during replacement. Matching extensions reuse the snapshot after restart, including those that add images. Changes to the model files, assistant, backend, context, precision or anything inside the saved prefix prevent a hit. The engine checks file size and checksum and recomputes on damaged or missing snapshots. It prunes expired and least recently used files on open and after writes. Oversized snapshots are skipped. The terminal Go chunk reports `DiskReadBytes` and `DiskWriteBytes` for successful transfers.

### Sharing prompts across conversations

Keys are isolated by default. On a trusted server use `-shared-prefix` (`Options.SharedPrefix`) with a positive `-session-cache-mib` to reuse a matching prompt from another idle conversation. Enable it only when all clients can share a cache. Hit counts and timing can reveal whether a prompt has appeared before.

```sh
task server REPO=Qwen/Qwen4-35B-A3B BACKEND=cuda CONTEXT=32768 -- -session-cache-mib 2048 -shared-prefix -paged-kv
```

Use a different `prompt_cache_key` for each agent. For repeated system instructions and tools, mark the common boundary on each request. Recurrent models such as Qwen4 need a saved boundary at or before the first change. Interval checkpoints also work. Pure attention can branch from matching live text rows. The search checks the exact token IDs, each image and expiration, stops at the marked prompt, and ignores generated continuations and other keys' disk files. Explicit mode without a marker disables both reads and writes.

The Go terminal chunk includes `SharedTokens` in `CachedTokens`. CPU and Metal copy the matching history into private storage. With CUDA and `-paged-kv`, `SharedKVBytes` counts complete target KV pages mapped directly from the other conversation. Partial pages and mutable decoder state stay private. An edit detaches affected pages before the first write. The retention budget and `SessionBytes` conservatively charge the full mapped size to each conversation, even when physical pages are shared.

See [shared Qwen4 prompts](../models/qwen-4.md#shared-prefixes), the [prompt reuse benchmark](../benchmarks.md#prompt-reuse-measurements) and [edited project prompts](../benchmarks.md#editing-the-question-after-a-large-project-prompt).
