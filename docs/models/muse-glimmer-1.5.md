# Muse Glimmer 1.5 30B

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Choose the checkpoint first. INT4 and NVFP4 were trained separately. Each has its own optional DFlash-2 assistant. Use the same target and assistant format for every request.

[INT4](#int4) · [NVFP4](#nvfp4) · [Sampling and reasoning](#sampling-and-reasoning) · [Muse DFlash-2](#muse-dflash-2) · [Benchmarks](#benchmarks) · [Other benchmark runs](#other-benchmark-runs) · [Muse on the Air](#muse-on-the-air) · [Implementation](#implementation) · [Related guides](#related-guides)

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| [Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | Original fractional INT4, higher-precision activations | 16.05 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | Original E2M1 weights with E4M3 block scales | 17.43 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |

## INT4

Use INT4 on a 32 GB Mac. On CUDA, start with higher-precision activations or explicitly enable [INT24 decode](#cuda-activation-precision).

### MacBook Air M4 (32 GB)

Use the INT4 checkpoint on this Mac. Its text weights occupy about 14.37 GB and retain their trained scales and offsets. The INT4 and NVFP4 repositories contain different trained checkpoints. The loader reads the original normalization offsets from safetensors and adds one in FP32, matching the [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L100-L113). The [Unsloth conversion notes](https://unsloth.ai/docs/models/muse-glimmer) cover a separate GGUF layout.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
WINGMAN_METAL_BATCH=512 task server REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 NAME=muse \
  BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-INT4-assistant -draft-tree -draft-tokens 7
```

On this Air the [17-tool request](../agents.md#coding-agent-measurements) spent 550.25 seconds reaching the first sampled token and another 8.32 seconds completing the call. For interactive coding use Qwen4 locally or serve Muse from the Spark. [The same prompt on MLX](#muse-on-the-air) also spent most of its time on prefill.

### MacBook Pro M4 Max (128 GB)

For code generation, try a seven-proposal tree with the matching assistant. To compare with ordinary decoding, remove the `-- -dflash2 ... -draft-tree` line and its preceding backslash. For the [benchmarks](#decode-comparison), use a 4,096-token context and FP32 KV.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task download REPO="meta-models/$model-assistant"
WINGMAN_METAL_BATCH=512 task server REPO="meta-models/$model" NAME=muse \
  BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 "$model-assistant" -draft-tree
```

### DGX Spark

For these CUDA examples, first [configure the Spark](../setup.md#spark-environment).

Start with the original INT4 weights, standard activations and the matching assistant. With `-draft-tree` the assistant proposes seven candidates per check. See [choosing a tree width](#choosing-a-tree-width) for the measurements.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task download REPO="meta-models/$model-assistant"
task server REPO="meta-models/$model" NAME=muse \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 "$model-assistant" -draft-tree
```

#### Optional INT24 decode

`WINGMAN_CUDA_MUSE_INT24=1` changes activation precision and can change the answer. To reproduce the earlier coding results, also set `-draft-tokens 11`. On the [17-tool request](../agents.md#coding-agent-measurements), the [11-candidate tree](#muse-dflash-2) finished both turns in 29.68 seconds. The 15-candidate tree took 30.49 seconds. Both are medians of three runs. A seven-guess chain took 31.93 seconds in one run. All three settings returned the same 329-token answer and reused 17,233 of 17,865 tokens on the second turn. See also [sampled code generation](#sampled-generation).

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
WINGMAN_CUDA_MUSE_INT24=1 task server REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 NAME=muse \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-INT4-assistant -draft-tree -draft-tokens 11
```

## NVFP4

For Metal on the M4 Max, set `model=Muse-Glimmer-1.5-30B-NVFP4` in the [server example](#macbook-pro-m4-max-128-gb). This changes both model names.

### CUDA on the Spark

Use the NVFP4 assistant with the NVFP4 target. The command below uses the checkpoint's E2M1 weights and higher-precision activations.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
task server REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 NAME=muse \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-NVFP4-assistant -draft-tree -draft-tokens 7
```

On a Spark build with `CUDA_ARCH=sm_121a`, add **both** `WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1` for faster NVFP4 prefill. The [projection dispatcher](../../internal/kernels/projection/dispatch.cuh) uses native FP4 Tensor Cores for calibrated feed-forward projections in prompt batches of at least 64 tokens. Other wide projections and fused attention can use FP16 operands with FP32 accumulation. Decode and verification keep higher-precision activations. This can change the answer. Check agreement with `task bench-activations MODEL=Muse-Glimmer-1.5-30B-NVFP4 BACKEND=cuda`.

With only `WINGMAN_CUDA_FP4=1`, calibrated layers also use FP4 inputs during decode and verification, and attention keeps its FP32 reductions. At 16,384 input tokens on the Spark, this mode processed 427 tokens/s. The default processed 919 and the combination processed 1,422 in single runs. The [coding replay](../agents.md#coding-agent-comparison) also measures time spent generating the answer.

At 130,944 input tokens with FP32 KV, prefill went from 698 tokens/s by default to 971 with both switches. Decode stayed near 3.9 tokens/s and the greedy replies differed. On a separate 4,096-token prompt with 192 teacher-forced steps, FP16 + FP4 agreed with the default's top choice 185 times (mean KL 0.002417 nats). FP4 alone agreed 167 times (0.039829 nats). Reproduce the [precision check](#cuda-activation-precision) with `PREFILL=4096 DECODE=192`.

## Sampling and reasoning

Greedy decoding is the default. With `-model-sampling`, Muse uses the preset below. See [sampling and reasoning effort](../architecture/generation.md#sampling-and-reasoning-effort) for overrides.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Muse Glimmer, both formats](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/generation_config.json) | 1 | 0.95 | 64 | 0 | 0 |

Use `-reasoning-effort` in the CLI or `Request.ReasoningEffort` in Go. The values below are the settings sent to the model.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer | 8, direct reply | 8 | 8 | 32 | 256 | 512 |

## Muse DFlash-2

Pair the target with its own [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) or [NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) assistant. The assistant download adds 1.75 GB for INT4 or 1.87 GB for NVFP4. It also needs its own attention cache. As in [vLLM's DFlash-2 implementation](https://github.com/vllm-project/vllm/blob/632a43f680884de8777b8f5096853e1c6b9c6b40/vllm/model_executor/models/qwen3_dflash2.py), the five-layer assistant uses intermediate target states, a masked block and a learned selector. It shares the target embedding and output head.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task download REPO=meta-models/Muse-Glimmer-1.5-30B-INT4-assistant

# MacBook Air M4
task run REPO="meta-models/$model" PROMPT='Write a bounded LRU cache in Go.' \
  -- -dflash2 "$model-assistant" -draft-tree -draft-tokens 7 -max-tokens 512

# DGX Spark
WINGMAN_CUDA_MUSE_INT24=1 task run REPO="meta-models/$model" PROMPT='Write a bounded LRU cache in Go.' \
  -- -dflash2 "$model-assistant" -draft-tree -draft-tokens 11 -max-tokens 512
```

DFlash-2 normally proposes a chain of three tokens on CUDA or seven on Metal. Set `-draft-tokens` to choose 1–15 proposals per check. The CLI reports the number of accepted proposals and target checks. In Go, set `Options.DFlash2`, `Options.DraftTokens` and optionally `Options.DraftTree`. The terminal chunk includes `Chunk.Speculation`.

With `-draft-tree`, the [selector](../../pkg/model/muse/tree.go) spends the same budget on several possible continuations. This follows the idea in [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/README.md#benchmarks). Each candidate attends to its own ancestors. The target draws one token at a time along the matching branch. Discarded siblings consume no random draws. Only the selected path stays in the live KV cache.

Tree verification requires Muse and its matching assistant. Use FP32 KV for the timings below. The tree defaults to seven proposals on Metal and CUDA. This includes INT24 decode. Set `-draft-tokens 11` to use the wider tree shown in some earlier benchmarks. Each target call also checks the last emitted token. Short prefixes under 64 tokens and single guesses use a chain. Use `DRAFT_TREE=1` with `task bench-spec`, `task bench-sampled`, `task bench-chat`, `task bench-ds4` or `task test-model`. The model test checks each tree row against a separate pass through its ancestors and tests the next prediction after retaining a branch.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task test-model MODEL="$model" ASSISTANT="$model-assistant" DRAFT_TREE=1
WINGMAN_CUDA_MUSE_INT24=1 task bench-spec BACKEND=cuda MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=11
```

## Benchmarks

[Decode comparison](#decode-comparison) · [Greedy chat](#greedy-chat) · [Mixed chat requests](#mixed-chat-requests) · [Sampled Go code](#sampled-go-code) · [Choosing a tree width](#choosing-a-tree-width) · [Coding replay on the M4 Max and GB10](#coding-replay-on-the-m4-max-and-gb10) · [Other benchmark runs](#other-benchmark-runs)

### Decode comparison

On 30 December 2026 we compared Wingman `21749e6` with the kernels in `398fa22` on a 40-core M4 Max with 128 GB of memory and a ThinkStation PGX with an NVIDIA GB10. Rates show **before → after** in generated tokens/s, excluding prefill. The column headings give prompt lengths. We used FP32 KV, standard activations and one active inference job per GPU.

Both builds used seven proposals with the matching assistant for DFlash-2. We measured ordinary decoding before the final CUDA change, which only affects the DFlash-2 assistant.

| GPU | Muse | 128 | 512 | 2,048 | Pooled | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4 Max | INT4 | 13.57 → 13.56 | 12.14 → 13.08 | 11.36 → 13.07 | 12.29 → 13.23 | +7.7% |
| M4 Max | INT4, tree | 13.18 → 15.19 | 13.80 → 16.23 | 10.31 → 12.53 | 12.23 → 14.47 | +18.3% |
| M4 Max | NVFP4 | 8.50 → 10.93 | 7.44 → 8.56 | 6.55 → 8.77 | 7.41 → 9.30 | +25.5% |
| M4 Max | NVFP4, tree | 7.49 → 9.62 | 10.42 → 14.53 | 7.30 → 10.34 | 8.19 → 11.13 | +36.0% |
| GB10 | INT4 | 13.97 → 14.46 | 13.55 → 14.41 | 12.63 → 13.94 | 13.36 → 14.27 | +6.8% |
| GB10 | INT4, tree | 10.50 → 18.08 | 10.70 → 18.32 | 8.36 → 14.92 | 9.73 → 16.96 | +74.3% |
| GB10 | NVFP4 | 11.32 → 12.83 | 11.03 → 12.78 | 10.45 → 12.49 | 10.92 → 12.70 | +16.3% |
| GB10 | NVFP4, tree | 8.19 → 17.44 | 10.26 → 22.31 | 7.56 → 16.37 | 8.53 → 18.38 | +115.5% |

We kept both builds warm, took turns every eight decode steps and finished any verification in progress before switching. We ran two passes of 96 greedy steps at each length, reversing the order on the second pass. Each pooled rate divides 576 steps by total decode time. All 48 pairs matched on the generated token IDs and the first and last logit vectors.

Throughput varied with temperature and run order. In separate GB10 runs, ordinary INT4 was 4.3% slower at 128 tokens and 1.6% slower at 512. When we alternated complete requests over four passes, the pooled rate was 13.32 → 14.26 tokens/s (+7.0%). Prefill changed by 0.4%. For short INT4 prompts, run order can outweigh the decode gain.

**Longer prompts** used the same paired method with one pass per row. The 65,536-token test exercises the CUDA attention path beyond 32K. The token and logit checks also matched here.

| GPU | Muse | Prompt tokens | Steps | Decode tokens/s | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Max | INT4 | 8,192 | 96 | 9.17 → 10.66 | +16.3% |
| M4 Max | NVFP4 | 8,192 | 96 | 7.98 → 11.95 | +49.6% |
| GB10 | INT4 | 16,384 | 64 | 11.11 → 13.31 | +19.8% |
| GB10 | INT4, tree | 16,384 | 64 | 10.87 → 18.98 | +74.5% |
| GB10 | INT4 | 65,536 | 48 | 7.16 → 11.08 | +54.7% |
| GB10 | INT4, tree | 65,536 | 48 | 6.70 → 14.01 | +109.1% |

To run the same short prompts on your device, install the target and assistant, then run the following from the repository root. For NVFP4, change the suffix in `model`. The standard benchmark reports medians for a single build. `WM_BENCH_HASHES=1` prints both checksums outside the decode timer.

```sh
model=Muse-Glimmer-1.5-30B-INT4
WM_BENCH_HASHES=1 task bench-ds4 MODEL="$model" KV_BITS=32 CONTEXT=4096 LENGTHS=128,512,2048
WM_BENCH_HASHES=1 task bench-ds4 MODEL="$model" KV_BITS=32 CONTEXT=4096 LENGTHS=128,512,2048 \
  ASSISTANT="$model-assistant" DRAFT_TREE=1 DRAFT_TOKENS=7
```

The [tree test](#muse-dflash-2) compared each branch with a separate pass through its ancestors and repeated the check after keeping one branch. At seven proposals, all 1,616,384 logits matched at each stage on both GPUs and both formats. On CUDA, six proposals matched on 1,414,336 logits at each stage. INT4 with INT24 decode and 11 proposals matched on 2,424,576.

### Greedy chat

The [chat benchmark](../benchmarks.md#speculative-decoding-measurements) includes prefill. Each value is the median output rate in tokens/s for three requests with 96 output tokens and an empty prompt cache. Ordinary rates are for the updated build. The seven-proposal tree columns compare **before → after** at the same width. Each tree produced exactly the ordinary token IDs, text and finish reason for its build.

| GPU | Model | Explanation, ordinary | Explanation, tree | Go, ordinary | Go, tree |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Max | INT4 | 9.03 | 9.94 → 12.31 | 9.29 | 17.81 → 15.59 |
| M4 Max | NVFP4 | 8.75 | 11.41 → 14.18 | 10.19 | 14.43 → 17.53 |
| GB10 | INT4 | 13.61 | 14.64 → 24.36 | 13.61 | 22.98 → 37.17 |
| GB10 | NVFP4 | 12.23 | 12.64 → 25.66 | 12.23 | 17.34 → 34.43 |

The Go task accepted more proposals per verification than the B-tree explanation. With the updated build, both tasks ran faster with a tree than with ordinary decoding. In the separate INT4 runs on the M4 Max, the Go task was slower than with the previous build. See [mixed chat requests](#mixed-chat-requests) for the alternating comparison. Use `WM_SPEC_PROMPT` with `task bench-spec` to test your own workload.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task bench-spec MODEL="$model" CONTEXT=4096 KV_BITS=32 DRAFT_TREE=1 DRAFT_TOKENS=7 RUNS=3 GENERATE=96
```

### Mixed chat requests

For this comparison we enabled trees and used **each build’s default** proposal count. The M4 Max used seven proposals throughout. On the GB10 the previous build used 11 for INT4 and three for NVFP4. The updated build uses seven for both. The table compares `21749e6` with `398fa22`. The CUDA results include the effect of the new defaults.

| GPU | Model | Proposals | Output tokens/s | Change | Faster requests |
| --- | --- | ---: | ---: | ---: | ---: |
| M4 Max | INT4 | 7 | 14.61 → 15.67 | +7.2% | 10 / 14 |
| M4 Max | NVFP4 | 7 | 11.12 → 13.12 | +17.9% | 14 / 14 |
| GB10 | INT4 | 11 → 7 | 12.08 → 29.81 | +146.8% | 14 / 14 |
| GB10 | NVFP4 | 3 → 7 | 19.75 → 27.94 | +41.5% | 14 / 14 |

We alternated complete requests with an empty prefix cache, FP32 KV and a 4,096-token context. Each rate divides total output tokens by total time including prefill. Eight greedy requests covered explanation, code, JSON, travel and arithmetic. Six more used the model’s sampling settings and fixed seeds. Each request allowed 96 tokens. All 56 pairs matched on output tokens, visible text and finish reason.

On M4 Max INT4 the greedy Go request ran at 18.84 → 22.70 tokens/s in this test, reversing the [separate-run result](#greedy-chat). The pooled result describes this mix of requests. Individual prompts can be slower.

### Sampled Go code

The [sampled benchmark](../benchmarks.md#sampled-generation) times generation after the first token. We used seven proposals in both builds, an empty prefix cache and the model’s sampling settings. Each row pools 285 decode tokens across seeds 1–3. The arrows compare `21749e6` with `398fa22`.

| GPU | Model | Decode tokens/s | Change |
| --- | --- | ---: | ---: |
| M4 Max | INT4 | 32.47 → 30.21 | -7.0% |
| M4 Max | NVFP4 | 28.83 → 30.97 | +7.4% |
| GB10 | INT4 | 19.89 → 33.77 | +69.8% |
| GB10 | NVFP4 | 17.75 → 37.02 | +108.6% |

All 12 pairs matched on token checksums. Every retry reused all 183 input tokens and reproduced the output tokens and finish reason.

The M4 Max INT4 result fell on this prompt. A repeat of the command below on the updated Mac build alone reproduced the same outputs at 39.61 tokens/s for INT4 and 39.42 for NVFP4. Run order and load can affect a single prompt. See [mixed chat requests](#mixed-chat-requests) for alternating runs that include prefill.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task bench-sampled MODEL="$model" ASSISTANT="$model-assistant" CONTEXT=4096 KV_BITS=32 \
  DRAFT_TREE=1 DRAFT_TOKENS=7 GENERATE=96 RUNS=3 RETRY=1 \
  PROMPT='Implement a bounded LRU cache in Go with Get and Put, using the standard library. Include a unit test. Start with the code.'
```

### Choosing a tree width

Start with seven proposals for both checkpoints. The proposals and the previous token fill one eight-row tile. To try six or eleven, use `-draft-tokens` on the CLI, `Options.DraftTokens` in Go or `DRAFT_TOKENS` with a benchmark task. The target still verifies every selected branch.

| GPU | Model | 6 proposals | 7 proposals | 11 proposals |
| --- | --- | ---: | ---: | ---: |
| M4 Max | INT4 | 14.88 | 15.67 | — |
| M4 Max | NVFP4 | 13.08 | 13.12 | — |
| GB10 | INT4 | 29.77 | 29.88 | — |
| GB10 | NVFP4 | 27.94 | 27.89 | — |
| GB10 | INT4 with INT24 decode | 31.75 | 31.88 | 30.31 |

We repeated the [14 chat requests](#mixed-chat-requests) at each width. The table gives pooled output tokens/s including prefill. We alternated widths on the same device with the updated assistant. The GB10 had a separate model loaded but idle during these tuning runs. Six and seven proposals were within 0.5% of each other on the GB10. At each precision the outputs and finish reasons matched across widths.

`WINGMAN_CUDA_MUSE_INT24=1` opts into INT24 decode on INT4. For NVFP4, see [the two prefill switches](#cuda-on-the-spark). These precision changes can affect the answer. Check [agreement on representative inputs](#cuda-activation-precision) before enabling them.

### Coding replay on the M4 Max and GB10

We sent the same 16-tool request to each build using Muse INT4, a seven-proposal tree, FP32 KV and a 131,072-token context. The first turn contained 14,715 input tokens. These single measurements compare `21749e6` with `398fa22`, **before → after**. They exclude server startup and the time spent reading the file.

| GPU | First tool call, s | First text after file, s | Both turns, s | Answer tokens | Cached retry |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 Max | 138.87 → 118.97 | 20.37 → 22.57 | 168.52 → 149.24 | 533 | 15,302 / 15,302 |
| GB10 | 18.55 → 17.58 | 16.21 → 9.67 | 43.91 → 32.32 | 533 | 15,302 / 15,302 |

The client accepted one `read` of `paths.go`, supplied the file and checked both directory overrides and the exact INT4 cache layout in the answer. The answer matched byte for byte between builds on each device. On the M4 Max the first tool call arrived sooner, but the first text after returning the file took longer. Repeating the second turn reused its entire input and produced the same answer. The [17-tool comparison](../agents.md#coding-agent-measurements) uses a different prompt.

## Other benchmark runs

[Longer contexts](#longer-contexts) · [Filling a 128K window](#filling-a-128k-window) · [Model startup](#model-startup) · [Prefill and decode](#prefill-and-decode) · [CUDA activation precision](#cuda-activation-precision) · [Speculative decoding measurements](#speculative-decoding-measurements) · [Sampled generation](#sampled-generation) · [Tool results with prompt reuse](#tool-results-with-prompt-reuse) · [Retrying a long generation](#retrying-a-long-generation) · [Reusing an edited prompt](#reusing-an-edited-prompt) · [Coding with 17 tools](#coding-with-17-tools)

These measurements used the proposal counts, activation settings and hardware listed in each section. The [benchmark guide](../benchmarks.md) explains how to repeat the tests.

### Longer contexts

Each cell shows **prefill / decode tokens per second** for a fresh prompt and 96 greedy decode steps. See the [long-context protocol](../benchmarks.md#longer-contexts).

The Spark runs in this table use the INT4 checkpoint, FP32 KV and 1,024-token prompt batches. The tree uses the paired INT4 assistant. DFlash-2 throughput varies with the predictability of the continuation. At 16,384 tokens, the first and last greedy token IDs matched across all settings.

| DGX Spark | 128 | 512 | 2,048 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 607.62 / 13.86 | 911.10 / 13.53 | 955.43 / 12.82 | 946.02 / 11.99 | 925.62 / 10.98 |
| INT24 decode | 605.02 / 13.08 | 907.74 / 12.78 | 961.71 / 12.13 | 947.49 / 11.37 | 927.52 / 10.44 |
| INT24 decode, DFlash-2 tree with 11 proposals | 602.54 / 16.80 | 889.79 / 17.00 | 943.84 / 12.56 | 930.59 / 12.26 | 912.44 / 20.40 |

```sh
model=Muse-Glimmer-1.5-30B-INT4
task bench-ds4 MODEL="$model"
WINGMAN_CUDA_MUSE_INT24=1 task bench-ds4 MODEL="$model"
WINGMAN_CUDA_MUSE_INT24=1 task bench-ds4 MODEL="$model" ASSISTANT="$model-assistant" \
  DRAFT_TREE=1 DRAFT_TOKENS=11
```

### Filling a 128K window

Each cell gives **appended input / decode tokens per second** in one [incremental run](../benchmarks.md#filling-a-128k-window) with FP32 KV, INT4 weights and INT24 decode. The final 128-token reply fills the window.

| DGX Spark model and decoding | 16,384 | 32,768 | 65,536 | 130,944 |
| --- | ---: | ---: | ---: | ---: |
| Muse INT4, INT24 decode, ordinary | 948.68 / 10.40 | 861.89 / 8.60 | 770.83 / 6.17 | 639.77 / 3.75 |
| Muse INT4, INT24 decode, DFlash-2 tree 11 | 923.31 / 24.57 | 841.72 / 10.70 | 755.14 / 6.03 | 629.36 / 2.91 |

For ordinary decoding, omit `ASSISTANT`, `DRAFT_TREE` and `DRAFT_TOKENS`.

```sh
lengths=16384,32768,65536,130944
name=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-intervals MODEL="$name" BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 ASSISTANT="$name-assistant" DRAFT_TREE=1 DRAFT_TOKENS=11
```

### Model startup

Median [time to open the model](../benchmarks.md#model-startup) in three fresh processes per loader with cached weights, a 131,072-token context and FP32 KV.

| Device | Model | Prior open | Open | Less time |
| --- | --- | ---: | ---: | ---: |
| Spark | Muse INT4 | 3.59 s | 2.69 s | 25.0% |
| Spark | Muse NVFP4 | 3.64 s | 2.78 s | 23.8% |

### Prefill and decode

Rates are tokens/s on the [warm prompt benchmark](../benchmarks.md#current-prefill-and-decode-throughput) with FP32 KV, a 4,096-token context and eight teacher-forced decode steps per trial.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Muse INT4, INT24 decode | 607.09 | 907.44 | 959.92 | 12.64 |
| DGX Spark | Muse INT4 | 615.73 | 915.52 | 961.89 | 13.48 |
| DGX Spark | Muse NVFP4, calibrated FP4 MLP | 583.65 | 952.78 | 841.80 | 11.55 |
| DGX Spark | Muse NVFP4, higher-precision activations | 578.00 | 846.97 | 930.35 | 11.17 |
| MacBook Air M4 | Muse INT4 | 32.43 | 36.06 | 34.79 | 6.30 |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | 33.23 | 32.56 | 32.01 | 3.66 |

```sh
# DGX Spark, with the environment from docs/setup.md
task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-prefill MODEL=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4

# Additional MacBook Air M4 runs
task bench-prefill REPO=meta-models/Muse-Glimmer-1.5-30B-INT4
task bench-prefill REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### CUDA activation precision

[Accuracy check on the Spark](../benchmarks.md#cuda-activation-precision) after a 2,048-token prompt. Top-1 counts matches over 64 predictions. KL divergence and next-token losses are in nats.

| Checkpoint | CUDA mode | Top-1 | Mean KL | Default loss | Selected loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse INT4 | INT24 decode | 64/64 | <0.000001 | 2.707995 | 2.707995 |
| Muse NVFP4 | Calibrated FP4 MLP | 61/64 | 0.033544 | 2.673638 | 2.686174 |

For Muse INT4, `WINGMAN_CUDA_MUSE_INT24=1` enables [integer tensor-core projections](../../internal/kernels/projection/muse_int24.cuh) for decode and verification on SM80 and newer. Each group of 256 activations gets one scale. Three INT8 products reconstruct the signed 24-bit dot product with FP32 accumulation. This keeps the downloaded INT4 weights, their scales and offsets, and the large prompt kernels unchanged. Rounding can still change an answer. Compare ordinary and assisted decoding with the same setting.

```sh
task bench-activations MODEL=Muse-Glimmer-1.5-30B-INT4
task bench-activations MODEL=Muse-Glimmer-1.5-30B-NVFP4
```

### Speculative decoding measurements

[Greedy chat](../benchmarks.md#speculative-decoding-measurements) with 96 output tokens per prompt, including prefill. Each rate is the median of three trials. Multipliers compare assisted and ordinary decoding on the same build. Fractions show accepted proposals out of all proposals checked.

| Device | Checkpoint | Method | B-tree tokens/s | Accepted | Go tokens/s | Accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2, 7 guesses | 17.70 (1.37×) | 47/323 | 32.70 (2.54×) | 70/163 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2, 15 guesses | 17.55 (1.36×) | 48/647 | 32.03 (2.49×) | 70/331 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 11 proposals | 23.01 (1.79×) | 59/366 | 38.22 (2.97×) | 74/203 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 15 proposals | 23.13 (1.79×) | 60/471 | 37.42 (2.91×) | 74/270 |
| DGX Spark | Muse INT4 | DFlash-2 | 20.35 (1.49×) | 48/137 | 29.11 (2.13×) | 63/92 |
| DGX Spark | Muse NVFP4, calibrated FP4 MLP | DFlash-2 | 19.84 (1.72×) | 53/123 | 26.24 (2.27×) | 64/92 |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 | 17.68 (1.57×) | 52/125 | 21.28 (1.89×) | 60/102 |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 tree, 3 proposals | 18.07 (1.60×) | 53/122 | 21.45 (1.90×) | 60/102 |
| MacBook Pro M4 Max | Muse INT4 | DFlash-2 tree, 7 proposals | 12.32 (0.89×) | 59/242 | 21.21 (1.82×) | 72/149 |
| MacBook Pro M4 Max | Muse NVFP4 | DFlash-2 tree, 7 proposals | 13.70 (1.38×) | 62/218 | 17.28 (1.80×) | 71/157 |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 7 proposals | 4.05 (1.08×) | 58/246 | 5.71 (1.54×) | 72/149 |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 15 proposals | 3.57 (0.82×) | 60/471 | 4.94 (1.15×) | 74/270 |
| MacBook Air M4 | Muse INT4 | DFlash-2, 7 guesses | 2.61 (0.75×) | 47/323 | 4.89 (1.49×) | 70/163 |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | DFlash-2 | 3.05 (1.19×) | 54/271 | 4.30 (1.66×) | 70/164 |

In this earlier M4 Max run, the seven-proposal tree helped both Muse checkpoints on Go. With INT4 it needed 22 target checks on Go and 36 on the B-tree explanation. Ordinary INT4 was faster on the explanation.

The seven-candidate Muse INT4 tree on the MacBook Air M4 improved both prompts. Its chain of seven guesses helped the Go task and slowed the B-tree explanation. A wider tree reduced checks from 22 to 20 on Go but took longer per check.

```sh
# DGX Spark
model=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4
task bench-spec MODEL="$model"
WINGMAN_CUDA_MUSE_INT24=1 task bench-spec MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=11
model=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
WINGMAN_CUDA_FP4=1 task bench-spec MODEL="$model"
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=3

# MacBook Air M4
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-INT4
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 DRAFT_TREE=1 DRAFT_TOKENS=7
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### Sampled generation

On a DGX Spark we used Muse INT4 with INT24 decode, DFlash-2, FP32 KV and a 131,072-token context. Each setting generated up to 700 tokens per answer with temperature 1, top-p 0.95 and top-k 64. The rates below are tokens/s. The long input contained 25,389 tokens.

| Draft strategy | Write code | Edit code | Explain code | Long context | All 27 answers | Tokens per step | ms per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain, 7 guesses | 41.28 | 56.28 | 29.21 | 19.33 | 27.69 | 3.33 | 120.44 |
| Tree, 11 proposals | 48.80 | 72.44 | 34.31 | 21.88 | 32.38 | 4.03 | 124.51 |
| Tree, 15 proposals | 52.28 | 79.27 | 34.96 | 20.99 | 33.11 | 4.34 | 131.18 |

All 27 output lengths and token checksums matched across strategies. The pooled rate covers 16,905 tokens after the first token of each answer. The [upstream results](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/README.md#benchmarks) use an RTX 3090, a GGUF checkpoint and an 8-bit KV cache. The hardware and execution settings differ.

To repeat [glimmer-turbo’s nine prompts](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/bench/bench.py), run the following on the Spark. The [prompt builder](../../scripts/glimmer-prompts.go) verifies three pinned files and uses Git to apply only the patch for the source file in the long prompt. It does not execute the downloaded code or require Python, llama.cpp binaries or a GGUF model.

```sh
task glimmer-prompts
model=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-sampled BACKEND=cuda MODEL="$model" \
  ASSISTANT="$model-assistant" DRAFT_TREE=1 DRAFT_TOKENS=11 \
  PROMPTS=.cache/glimmer-turbo.json RUNS=3 GENERATE=700 CONTEXT=131072
```

See the [sampled benchmark method](../benchmarks.md#sampled-generation) for retry checks and prompt selection.

### Tool results with prompt reuse

[Time to first visible text](../benchmarks.md#prompt-reuse-measurements) after a tool result, including prefill and any private reasoning.

| Device | Checkpoint | Method | Reused / input tokens | Cached | Empty cache |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 11 proposals | 292 / 361 | 192.97 ms | 402.52 ms |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 tree, 3 proposals | 292 / 361 | 210.80 ms | 429.55 ms |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 7 proposals | 292 / 361 | 2831.57 ms | 9050.10 ms |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | DFlash-2 | 292 / 361 | 3492.49 ms | 11843.76 ms |

### Retrying a long generation

We asked Muse INT4 to review `engine.go`, then repeated the request on the same engine with the same seed. DFlash-2 used the settings above. Both requests generated 640 tokens. Each device reproduced its own output exactly, including the finish reason. These are single measurements to the **first sampled token**. The engine reuses the prompt and generates the response again.

| Device | Reused / input tokens | Empty cache | Retry |
| --- | ---: | ---: | ---: |
| DGX Spark | 4,832 / 4,832 | 5.16 s | 2.89 ms |
| MacBook Air M4 | 4,832 / 4,832 | 110.95 s | 27.82 ms |

The Mac run crossed the 512-row reserve and restored the saved window. On CUDA the default reserve covered this reply. `WINGMAN_CUDA_MUSE_INT24=1 task test-model` with the INT4 assistant and `DRAFT_TREE=1 DRAFT_TOKENS=15 CONTEXT=262144` also checked the CUDA restore after 1,056 new rows. All 3,232,768 target scores matched independent paths for each of FP32, INT8 and INT4 KV.

```sh
model=Muse-Glimmer-1.5-30B-INT4
prompt="$(printf 'Review the following Go file for a coding agent. Explain the cache lifecycle and write a complete table-driven test suite covering retries and cancellations. Include Go code and explain each case.\n\n'; cat engine.go)"

# MacBook Air M4
task bench-sampled MODEL="$model" ASSISTANT="$model-assistant" DRAFT_TREE=1 DRAFT_TOKENS=7 \
  PROMPT="$prompt" RUNS=1 RETRY=1 GENERATE=640 CONTEXT=131072

# DGX Spark
WINGMAN_CUDA_MUSE_INT24=1 task bench-sampled MODEL="$model" ASSISTANT="$model-assistant" \
  DRAFT_TREE=1 DRAFT_TOKENS=11 PROMPT="$prompt" RUNS=1 RETRY=1 GENERATE=640 CONTEXT=131072
```

### Reusing an edited prompt

Time to the validated `read` call after changing the question and keeping the project files. Each row compares one [explicit prefix cache hit](../benchmarks.md#editing-the-question-after-a-large-project-prompt) with one request using an empty cache. Both calls returned the same arguments.

| Device | Model | Reused / input tokens | Cached | Empty cache |
| --- | --- | ---: | ---: | ---: |
| DGX Spark | Muse INT4, INT24 decode, tree 11 | 17,162 / 17,234 | 1.69 s | 20.67 s |
| MacBook Air M4 | Muse INT4, tree 7 | 17,162 / 17,234 | 12.64 s | 583.92 s |

### Coding with 17 tools

Median seconds across three [coding replays](../agents.md#coding-agent-comparison) per build with a 131,072-token context and an empty cache. The client requested `paths.go`, then returned the file. The **Prior tool** column uses `0748d89`. The other timings use `9c329ef`. **Text** measures time to the first visible text after submitting the file. **Both** covers the two complete turns.

| Machine | Model and predictor | Input tokens | Prior tool | Tool | Text | Both | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max | Muse INT4, tree 7 | 17,853 | 128.20 s | 117.21 s | 16.36 s | 141.64 s | 485 |
| M4 Max | Muse NVFP4, tree 3 | 17,853 | 143.70 s | 121.26 s | 23.61 s | 166.35 s | 606 |
| Spark | Muse INT4, tree 11 | 17,853 | 21.21 s | 20.18 s | 9.43 s | 35.26 s | 485 |
| Spark | Muse NVFP4, tree 3 | 17,853 | 24.00 s | 22.68 s | 12.52 s | 43.19 s | 446 |
| Spark | Muse NVFP4, FP16 + FP4, tree 3 | 17,853 | 16.68 s | 16.27 s | 14.08 s | 39.43 s | 503 |

#### Five project files

An [earlier request](../agents.md#coding-agent-measurements) included five files and allowed up to 1,536 output tokens per turn. The Spark rows report medians of three trials and the Air row shows a single run.

| Device | Model and decoding | First input | Time to read call | First text after file | Both turns | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Muse INT4, INT24 decode, DFlash-2 tree with 11 proposals | 17,232 | 20.50 s | 4.34 s | 29.68 s | 329 |
| DGX Spark | Muse NVFP4, DFlash-2 tree with 3 proposals | 17,232 | 22.93 s | 6.84 s | 39.38 s | 334 |
| MacBook Air M4 | Muse INT4, DFlash-2 tree with 7 proposals | 17,232 | 558.58 s | 52.85 s | 635.14 s | 329 |

## Muse on the Air

Muse evaluates all of its [dense text layers](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/muse_glimmer.py) for every input token. Its 52 layers perform about 25.2 billion weight multiplications per token in the main attention and feed-forward projections. DFlash-2 can verify several output tokens together. It still has to read the whole prompt once.

We also ran the same 17,232 input token IDs through a standalone MLX 0.33.0 implementation on this Air. It used the official INT4 language weights with FP16 activations and KV, 512-token batches and no assistant. It took 579.16 seconds to reach the first token (29.75 tokens/s). The first ten greedy token IDs matched Wingman. This is a cross-check on the cost of the dense model. The activation precision, prompt pipeline and cache differ.

For a question about one file, we replayed the request with just the `read` schema, brief instructions and the question. We kept the INT4 model, seven-proposal tree and 131,072-token capacity fixed. The smaller request omitted the five project files and used automatic prefix matching without a cache key.

| Prompt | Input tokens | First sampled token | Validated read call | First text after file | Both turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full agent, 17 tools | 17,232 | 550.25 s | 558.58 s | 52.85 s | 635.14 s |
| One tool, brief instructions | 555 | 16.64 s | 32.22 s | 31.83 s | 82.49 s |

Both called `read` on `paths.go` and explained the two directory settings correctly. The shorter prompt produced a different answer. It is a separate workload. For a general-purpose agent, keep the project instructions and tools it needs.

## Implementation

See [Muse attention and projection kernels](../architecture/attention.md#muse-glimmer-and-dflash-2) for the Metal and CUDA paths. The [KV storage guide](../architecture/kv-cache.md#prompt-reuse) covers the sliding window and prompt checkpoints.

## Related guides

[Images and video](../architecture/vision.md) · [Weights and packing](../architecture/weights.md) · [KV cache](../architecture/kv-cache.md) · [Coding agents](../agents.md) · [Cross-model comparisons](../benchmarks.md)
