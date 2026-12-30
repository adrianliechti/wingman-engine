# Benchmarks

[Wingman Engine](../README.md) · [Models](../README.md#supported-models) · [Architecture](../README.md#architecture)

Start with a model to find its settings and measured results. This guide explains how the tests work and compares workloads shared by multiple models.

[Results by model](#results-by-model) · [Measure performance](#measure-performance) · [Prefill and decode](#prefill-and-decode) · [CUDA activation precision](#cuda-activation-precision) · [Speculative decoding measurements](#speculative-decoding-measurements) · [Sampled generation](#sampled-generation) · [Filling a 128K window](#filling-a-128k-window) · [Fixed input prefill](#fixed-input-prefill) · [Model startup](#model-startup) · [Prompt reuse measurements](#prompt-reuse-measurements) · [Editing the question after a large project prompt](#editing-the-question-after-a-large-project-prompt)

## Results by model

| Model | Prefill | Accuracy | Chat | Long context | Reuse |
| --- | --- | --- | --- | --- | --- |
| [Gemma 4](models/gemma-4.md) | [Prefill](models/gemma-4.md#prefill-and-decode) | — | — | — | — |
| [Qwen4](models/qwen-4.md) | [Prefill](models/qwen-4.md#prefill-and-decode) | [Accuracy](models/qwen-4.md#cuda-activation-precision) | [Chat](models/qwen-4.md#speculative-decoding-measurements) | [Long context](models/qwen-4.md#longer-contexts) | [Reuse](models/qwen-4.md#tool-results-with-prompt-reuse) |
| [Muse Glimmer](models/muse-glimmer-1.5.md) | [Prefill](models/muse-glimmer-1.5.md#prefill-and-decode) | [Accuracy](models/muse-glimmer-1.5.md#cuda-activation-precision) | [Chat](models/muse-glimmer-1.5.md#greedy-chat) | [Long context](models/muse-glimmer-1.5.md#longer-contexts) | [Reuse](models/muse-glimmer-1.5.md#tool-results-with-prompt-reuse) |
| [Mistral 5](models/mistral-5.md) | [Prefill](models/mistral-5.md#prefill-and-decode) | [Accuracy](models/mistral-5.md#cuda-activation-precision) | [Chat](models/mistral-5.md#speculative-decoding-measurements) | [Long context](models/mistral-5.md#longer-contexts) | [Reuse](models/mistral-5.md#tool-results-with-prompt-reuse) |
| [Inkling](models/inkling-2.md) | [Prefill](models/inkling-2.md#prefill-and-decode) | [Accuracy](models/inkling-2.md#cuda-activation-precision) | [Chat](models/inkling-2.md#speculative-decoding-measurements) | [Long context](models/inkling-2.md#longer-contexts) | [Reuse](models/inkling-2.md#tool-results-with-prompt-reuse) |

For a direct comparison of the original and updated Metal and CUDA kernels, see [Muse decode throughput](models/muse-glimmer-1.5.md#decode-comparison), [greedy chat](models/muse-glimmer-1.5.md#greedy-chat) and the [two-turn coding replay](models/muse-glimmer-1.5.md#coding-replay-on-the-m4-max-and-gb10).

For other workloads, see [Jina embeddings](models/jina-embeddings-v5.1.md#cuda-benchmarks), [passage reranking](models/jina-reranker-v3.5.md#cuda-benchmarks), [coding agent replays](agents.md#coding-agent-comparison) and [Qwen4 under concurrent load](models/qwen-4.md#concurrent-generation).

## Measure performance

The Metal benchmarks use a 32 GB MacBook Air M4 and a 128 GB MacBook Pro M4 Max with a 40-core GPU. The CUDA benchmarks use a DGX Spark GB10. Each run measures one request at a time and excludes model loading unless stated otherwise. Each speculative speedup compares two modes of the same build on the same prompt.

For comparable measurements, stop other model processes and run from the project root with a local snapshot. The standard benchmark downloads nothing and uses the same packed cache as `task run`.

```sh
task bench                                 # Metal on macOS, 128 prompt tokens and 32 decode steps
task bench-compare                         # warm Metal comparison in one process
task bench-chat                            # time to first token with and without prefix reuse
task bench-kv PREFILL=2048 DECODE=64       # compare full next-token distributions on ds4 text
task bench-weights PREFILL=2048 DECODE=256 # check Qwen4 or Mistral weights against source on Spark
task bench-activations                     # check CUDA math on the same weights and KV format
task bench-prefill                         # warm prompts, eight teacher-forced steps each
task bench-prefill CONTEXT=16384           # same inputs with a larger context limit
task bench-spec                            # ordinary and assisted greedy chat, two prompts
task bench-sampled PROMPT='Write an LRU cache in Go.' GENERATE=96  # separate first-token and decode times
task bench-ds4 LENGTHS=128,512,2048        # fresh prompts, 96 greedy decode steps each
task bench-ds4 MTP=1 LENGTHS=128,512,2048  # same prompts with the in-checkpoint predictor
task bench-intervals LENGTHS=2048,4096      # incremental prefill, 128 greedy steps at each frontier
task bench PREFILL=32 DECODE=8 BACKEND=cpu # shorter CPU check
```

`task bench` opens the model once and runs the [same text](../testdata/bench.txt) twice from position zero. The repeat pass can reuse pages in memory. Both passes rebuild the prompt state. The first open includes any packing, cache validation and Metal shader compilation. The ds4 sweeps and the KV, weight and activation comparisons fetch and verify their prompt file on first use. Set `WM_INPUT` to use a local text file. The model stays open between requests in `task server`.

* **Prefill** measures the time to process the prompt and produce the first logits.
* **Decode** evaluates one known continuation token per step, like [ds4-bench with teacher forcing](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_bench.c#L908-L911). This keeps the length fixed even if a model would stop early. The first step is measured after prefill. Steady throughput excludes that step. Tokenization, sampling and HTTP are outside these timers.
* **Metal** reports average time waiting for n-gram reads, CPU command encoding and GPU execution times per token. The tiled count is the number of dense matrix multiplications run by the SIMD-group kernel. GPU timestamps come from completed command buffers. Scheduling, copies and other overhead can account for the rest of the wall time.

## Prefill and decode

### Current prefill and decode throughput

`task bench-prefill` measures one prompt at a time using a pinned, checksum-verified copy of [*I promessi sposi*](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/speed-bench/promessi_sposi.txt). It warms the longest prompt, starts each trial with an empty KV cache and reports the median of three trials through 512 tokens and two at longer lengths. Each trial includes eight teacher-forced decode steps. The model tables report tokens/s with the indicated weights, FP32 KV and a 4,096-token context.

### Longer contexts

`task bench-ds4` follows the [ds4 Qwen4 protocol](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#measure-throughput) with 96 greedy decode steps, EOS excluded. The default lengths use a context limit of 16,480 tokens. Prompt chunk size can vary with device, position and available workspace. Rounding differences can change a close next-token choice, particularly on long inputs. Keep the batch settings fixed when comparing runs.

Each cell gives **prefill / decode tokens per second**. MTP decode time includes building the predictor cache for the prompt. For a fresh long prompt and a short reply on the M4 Air, ordinary decoding can finish sooner.

### Incremental prefill

`task bench-intervals` follows the [incremental context sweep](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/PERFORMANCE.md). It retains the previous prompt, measures only newly appended input, probes 128 greedy tokens, then restores recurrent state and KV before the next interval. The published DeepSeek results use a different model.

Each cell gives **appended prompt / decode tokens per second** for the last 2,048 input tokens at each context length.

## CUDA activation precision

`task bench-activations` holds each checkpoint, its weight packing and FP32 KV fixed on the Spark. After 2,048 prompt tokens, it compares 64 next-token distributions using the same continuation from *I promessi sposi*. Top-1 counts how often both modes picked the same token. Mean KL measures how much the distribution changed from the default. Both KL and mean next-token loss are in nats. This short passage checks numerical changes within a model. It cannot establish overall model quality.

Run with `CUDA_ARCH=sm_121a` on the Spark. The task tries the applicable modes automatically. Use `PREFILL`, `DECODE` and `WM_INPUT` to change the lengths or supply your own text.

```sh
task bench-activations
task bench-activations MODEL=NemoChonk-Nano-95B-A7B-Preview BITS=8
task bench-activations MODEL=Muse-Glimmer-1.5-30B-INT4
task bench-activations MODEL=Muse-Glimmer-1.5-30B-NVFP4
task bench-activations MODEL=Inkling-2-Mini
```

## Speculative decoding measurements

`task bench-spec` measures end-to-end generation in a warm engine with an empty prompt cache. It includes prompt rendering, prefill, drafting, verification and streaming. Loading is excluded. Each prompt has a 96-token greedy budget. The benchmark checks all sampled token IDs, including private tokens, along with completion text and finish reasons.

In the model guides, each chat cell gives assisted output tokens/s, the median of three trials. A multiplier above 1× means speculation was faster than ordinary decoding. The fraction counts accepted proposals out of all proposals checked. Both prompts generated 96 identical tokens with and without speculation. The Go prompt asks for an LRU cache and a unit test.

Use `MODEL` to select a target. For Muse, `ASSISTANT` defaults to `<MODEL>-assistant`. Override `DRAFT_TOKENS`, `CONTEXT`, `GENERATE`, `RUNS` or the environment variable `WM_SPEC_PROMPT` to measure another workload. The `input` column includes the chat template. For `task test-model` and `task bench-chat`, opt into speculation explicitly with `MTP=1` or `ASSISTANT=/path/to/assistant`.

## Sampled generation

`task bench-sampled` reports time to the first sampled token, including private reasoning. The generation rate divides all subsequent tokens by their combined generation time. It excludes loading, warmup and prompt processing. Each trial starts with an empty prompt cache. The token checksum includes the first token and lets you spot differences across runs. For exact greedy comparisons use `task bench-spec`.

Set `RETRY=1` to repeat each request with the same seed and a warm cache. The benchmark reports the reused prompt length and time to the first sampled token. It checks every generated token ID and the finish reason against the first run. Retry timings stay out of the pooled rate.

Use `PROMPT` for one question or `PROMPTS` for a local JSON array such as `[{"name":"review","text":"Review this Go function for edge cases. func last(s []int) int { return s[len(s)-1] }"}]`. Each entry is a user message. The benchmark uses the model sampling settings and seeds 1 through `RUNS`.

See [Muse sampled generation](models/muse-glimmer-1.5.md#sampled-generation) for the nine-prompt comparison.

## Filling a 128K window

The [coding exchange](agents.md#coding-agent-measurements) uses about 17K–22K input tokens. Here we filled **all 131,072 positions** with the public *I promessi sposi* benchmark. We appended 16,384, 16,384, 32,768 and 65,408 input tokens in sequence. Each pair gives **appended input / greedy decode tokens per second**. The final probe starts at 130,944 and generates 128 tokens. Each row is one run with the model already loaded. This checks throughput and context capacity. It does not measure retrieval accuracy.

[Qwen4](models/qwen-4.md#filling-a-128k-window) · [Muse Glimmer](models/muse-glimmer-1.5.md#filling-a-128k-window) · [Mistral 5](models/mistral-5.md#filling-a-128k-window) · [Inkling](models/inkling-2.md#filling-a-128k-window)

All runs used FP32 KV. Qwen4, Mistral and Inkling used FP16 prefill. Inkling also used packed NVFP4 / MXFP8 expert inputs. Decode time includes setting up predictor history for newly appended input when required. These probes add tens of thousands of tokens before a short reply. In a chat, a tool result may add only a few hundred tokens.

At the last interval Qwen4 led on prefill, and Mistral led on decode. Ordinary decoding was faster than speculation for all four 128-token replies there. With Muse at 16K, DFlash-2 more than doubled decode throughput. Choose settings for the expected conversation length and reply size.

To repeat the ordinary runs, omit `MTP`, `ASSISTANT`, `DRAFT_TREE` and `DRAFT_TOKENS` from the commands in the linked guides. Keep the CUDA settings unchanged.

## Fixed input prefill

We filled each window with one prompt from *I promessi sposi* and 128 greedy decode steps. Rates are tokens/s. We compared `0748d89` with `9c329ef` at the same precision. Qwen4 used INT4 weights with 64-value expert groups. Mistral used INT8 dense weights and MXFP4 experts. The Spark used `WINGMAN_CUDA_FP16=1` except for the default Qwen4 FP32 run. With INT4 or INT8 KV, the engine keeps the higher-precision path for affine projections.

[Qwen4](models/qwen-4.md#fixed-input-prefill) · [Mistral 5](models/mistral-5.md#fixed-input-prefill)

Each row is a single comparison. Within each pair, the first and last logit vectors and all 128 greedy token IDs matched byte for byte. To repeat the check, set `WM_BENCH_HASHES=1` for the [Metal](models/qwen-4.md#full-window-test-on-metal) or [CUDA](models/qwen-4.md#qwen4-prefill-with-packed-kv-on-the-spark) commands. Compare hashes across builds at the same precision and batch size.

## Model startup

The [GPU loader](../internal/gpu/weights.go) checks the CRC32 of up to eight large cached matrices while it uploads earlier weights. A missing or invalid pack goes through the usual load and conversion path. [Mistral's loader](../internal/checkpoint/mxfp4.go) reads each expert matrix and its scales together, with up to eight readers filling separate regions of the final buffer. Metal writes directly to shared storage. CUDA reuses a host buffer across packed matrices once each upload completes.

[Qwen4](models/qwen-4.md#model-startup) · [Muse Glimmer](models/muse-glimmer-1.5.md#model-startup) · [Mistral 5](models/mistral-5.md#model-startup) · [Inkling](models/inkling-2.md#model-startup)

Each row compares median `engine.Open` time in three fresh processes per loader, using the same inference code, a 131,072-token window and FP32 KV. We ran one warmup before each set of six measured opens, kept existing packs and left the OS file cache enabled. Storage and file cache state matter. For example, the first Mistral open with the prior loader on the Spark took 41.74 seconds. In each comparison the first and last logits and all 16 greedy tokens after a 2,048-token prompt matched exactly. A running server keeps the weights resident.

## Prompt reuse measurements

Use `task bench-chat` to compare token sequences and time to first visible text. See [how prompt reuse works](architecture/kv-cache.md#prompt-reuse). The [model tables](#results-by-model) include tool-result turns with speculation enabled. Use `MTP=1` for the built-in predictors or `ASSISTANT=…` for Muse.

## Editing the question after a large project prompt

For a new question about the same project, put the stable project files and the changing question in separate content parts. Mark the end of the files on **both** requests. For example, a Responses client can send this body to `/v1/responses` and change just the last text on the next request.

```json
{
  "model": "qwen4-35b-a3b",
  "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
  "input": [{
    "role": "user",
    "content": [
      {"type": "input_text", "text": "Project files go here.", "prompt_cache_breakpoint": {"mode": "explicit"}},
      {"type": "input_text", "text": "Which file resolves the model directory?"}
    ]
  }]
}
```

We split the [17-tool coding request](agents.md#coding-agent-measurements) just before the question, left out `prompt_cache_key`, and edited the wording of the question. For the empty-cache check we sent the edited request under a new key. The model guides report time to the validated `read` call on the **edited** request. Each pair produced identical tool arguments. Splitting the content can add separators and change the input length.

[Qwen4](models/qwen-4.md#reusing-an-edited-prompt) · [Muse Glimmer](models/muse-glimmer-1.5.md#reusing-an-edited-prompt)

These are single requests with a 131,072-token capacity. For a growing conversation where you append each tool result, use automatic reuse. Explicit mode limits reuse to the marked prefix.
