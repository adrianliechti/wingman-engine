# Qwen4

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

The 35B-A3B checkpoint supports text, images, video and tool calls. Start with [device settings](#qwen4-35b-a3b) for a local server or [choose a weight format](#local-weight-precision) to fit a memory budget.

[Qwen4-35B-A3B](#qwen4-35b-a3b) · [Local weight precision](#local-weight-precision) · [Qwen4 packing and calibration](#qwen4-packing-and-calibration) · [NVIDIA NVFP4](#nvidia-nvfp4) · [Sampling and reasoning](#sampling-and-reasoning) · [Multi-token prediction](#multi-token-prediction) · [Benchmarks](#benchmarks) · [Long-context performance](#long-context-performance) · [Coding agents](#coding-agents) · [Decoder architecture](#decoder-architecture) · [Related guides](#related-guides)

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | Pack locally to 4 or 8 bits, or keep source precision | 113.66 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |
| [NVIDIA Qwen4-35B-A3B](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) | NVFP4 routed experts, FP8 lexical table, original predictor | 46.91 GB | MacBook Air M4, CPU and Metal |
| [Tiny Qwen4 fixture](../../internal/testmodel/write.go) | Deterministic chat reply of `OK` | Generated offline | `task demo` |

## Qwen4-35B-A3B

[MacBook Air M4 (32 GB)](#macbook-air-m4-32-gb) · [MacBook Pro M4 Max (128 GB)](#macbook-pro-m4-max-128-gb) · [DGX Spark](#dgx-spark)

### MacBook Air M4 (32 GB)

Allow about 136 GB of disk space for the snapshot and the first 4-bit conversion. Keep the source files on a local SSD for the n-gram table. For higher precision, `BITS=8 EXPERT_BITS=4` uses 23.49 GB for the model. See [weight precision measurements](#qwen4-weight-precision-on-the-dgx-spark). A fully 8-bit model exceeds this Mac’s memory. For a large window, see the [128K coding agent test](#128k-coding-agent-test-on-metal). Run one full model at a time on a 32 GB Mac. A desktop app and a separate benchmark can share the on-disk packs while each reserves GPU memory and a KV cache.

For a coding session like the [18K exchange](#128k-coding-agent-test-on-metal), start with the default 32-value expert groups, 256-token batches and ordinary decoding.

```sh
WINGMAN_METAL_BATCH=256 task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen4-35b-a3b \
  BACKEND=metal BITS=4 KV_BITS=8 CONTEXT=131072 LISTEN=127.0.0.1:8081
```

For longer replies, adding `-- -mtp -draft-tokens 2` can speed up [generation](#speculative-decoding-measurements). The predictor needs extra memory as the conversation grows. With the default groups and MTP, macOS reported memory pressure at a batch of 256 and we stopped a 512-token run after sustained warnings. A 1,024-token batch ran out of GPU memory.

For a conversation likely to **fill 128K**, use the [full-window settings](#full-window-test-on-metal). These use ordinary decoding and 64-value groups for the routed experts. They leave more room for history. Changing group size can change the answer and requires a separate [expert pack](../architecture/weights.md).

`CONTEXT=131072` lets a conversation grow to 128K. The [wait for the first token](#time-to-first-token-on-the-m4-air) depends on how much uncached input you send. Start with the task, relevant tools and a few files. Let the agent read more as needed. Keep the server running and append tool results to the same conversation so it can [reuse the prefix](../architecture/kv-cache.md#prompt-reuse).

```sh
WINGMAN_METAL_BATCH=512 task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen4-35b-a3b \
  BACKEND=metal BITS=4 EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT=131072 LISTEN=127.0.0.1:8081
```

### MacBook Pro M4 Max (128 GB)

For a large coding session, choose a 128K or 256K window before starting the server. Both examples use ordinary decoding, INT4 weights, groups of 64 for routed experts and INT8 KV. The [full-window benchmark](#full-window-test-on-metal) uses the same settings.

```sh
context=131072  # 128K. Set context=262144 for 256K.
WINGMAN_METAL_BATCH=512 task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen4-35b-a3b \
  BACKEND=metal BITS=4 EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT="$context" LISTEN=127.0.0.1:8081
```

Use the [Wingman Agent command](../agents.md#connect-the-agent) in another terminal for a short request, or [send a large source tree](#128k-and-256k-coding-on-the-m4-max-and-spark) to exercise most of the window. The time to the first tool call depends on how many uncached tokens the agent sends.

### DGX Spark

For these CUDA examples, first [configure the Spark](../setup.md#spark-environment).

Use INT4 weights, FP32 KV, FP16 prefill and two MTP guesses for coding. If you need a smaller KV cache, [compact attention with INT8 KV](#qwen4-prefill-with-packed-kv-on-the-spark) also supports long prompts. On the 17-tool request, ordinary decoding and MTP with one, two or three guesses produced the same file read and 366-token answer. The two turns took 20.05, 17.32, 16.73 and 16.71 seconds respectively. Two guesses finished within 12 ms of three on this run and use less scratch space. See [CUDA activation precision](#cuda-activation-precision).

```sh
WINGMAN_CUDA_FP16=1 task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen4-35b-a3b \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -mtp -draft-tokens 2
```

The same download supports higher-precision weights. With two guesses and FP16 prefill, all three settings called `read` correctly. The replies varied, so use the [fixed-token comparison](#qwen4-weight-precision-on-the-dgx-spark) to measure agreement with the source model.

| Weight setting | Time to read call | First text after file | Both turns | Reply tokens |
| --- | ---: | ---: | ---: | ---: |
| `BITS=4` | 9.16 s | 0.45 s | 16.73 s | 366 |
| `BITS=8 EXPERT_BITS=4` | 9.30 s | 0.43 s | 16.86 s | 336 |
| `BITS=8` | 9.77 s | 0.46 s | 18.82 s | 371 |

## Local weight precision

These settings use the original Qwen4 source files.

| Task setting | Model weights | Suggested use |
| --- | ---: | --- |
| `BITS=4` (default) | 22.18 GB | 32 GB Apple silicon |
| `BITS=4 EXPERT_GROUP_SIZE=64` | 20.16 GB | More room for long conversations on a 32 GB Mac |
| `BITS=8 EXPERT_BITS=4` | 23.49 GB | Higher-precision dense layers on a 32 GB Mac or Spark |
| `BITS=0 EXPERT_BITS=4` | 25.79 GB | Original dense weights and 4-bit routed experts on Spark |
| `BITS=8` | 39.60 GB | DGX Spark or a larger Mac |
| `BITS=0` | Source precision | Reference comparisons on high-memory systems |

`EXPERT_BITS` overrides the precision of Qwen4's routed gate, up and down projections, including the MTP layer if enabled. Shared experts follow `BITS`. A zero override inherits `BITS`. In the CLI or server use `-expert-bits`. In Go set `Options.ExpertBits`.

`EXPERT_GROUP_SIZE=64` shares each INT4 scale and offset across twice as many routed expert weights. It saves 2.01 GB of model memory on Qwen4 and can change predictions. The default group size is 32. The option requires locally packed 4-bit Qwen4 or Gemma 4 routed experts. Use `-expert-group-size 64` in the CLI or server and `Options.ExpertGroupSize` in Go. Switching group sizes reuses the dense weights and original download. Keeping both sets of packed Qwen4 experts costs an extra 18.12 GB on disk for the 64-value groups, plus the optional MTP layer.

Estimates count weights used for text generation with the optional predictor off. Allow extra memory for the OS, tokenizer, recurrent state, activations and KV cache. At the default 4,096 tokens, keys and values including the compressed index use about 165 MiB. The 40.96 GB n-gram table stays on disk. The engine fetches 16 rows per token from the local SSD. For prompts spanning multiple GPU batches, it reads the next batch while processing the current one.

To move the model without its source shards, see [packing and calibration](#qwen4-packing-and-calibration).

### FP8 source weights

[Qwen’s FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/README.md) is a separate download with [60.16 GB of tensor data](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/model.safetensors.index.json). Qwen describes it as a quantized copy of the post-trained model. Wingman supports the original checkpoint, local packages and NVIDIA’s mixed NVFP4 release. `BITS=8` selects integer weights. `-table fp8` affects only the lexical table. The loader cannot open Qwen’s FP8 repository.

We checked 216 [128 × 128 blocks](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json) across the gate, up and down projections of one expert each in layers 0, 19 and 39. Conversion from the original BF16 weights reproduced all 216 scales and all 3,538,944 sampled E4M3 values exactly. This supports direct conversion for those tensors. It cannot establish the full training history. [vLLM’s note on quantization-aware training](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml#L361-L366) concerns the NVFP4 KV cache.

## Qwen4 packing and calibration

Plan a [standalone package](../architecture/weights.md#standalone-packages), write it to a new directory, check it and run it. Start from the original floating-point checkpoint. This example uses 64-value groups for routed experts and an FP8 lexical table.

```sh
task pack MODEL=Qwen4-35B-A3B EXPERT_GROUP_SIZE=64 -- -profile balanced -table fp8 -dry-run
task pack MODEL=Qwen4-35B-A3B EXPERT_GROUP_SIZE=64 OUTPUT=./models/qwen-small -- -profile balanced -table fp8
task verify MODEL=./models/qwen-small
task run MODEL=./models/qwen-small BACKEND=metal
```

| Packing option | Effect |
| --- | --- |
| `-profile uniform` (default) | Use the requested precision for eligible matrices, preserving small control weights and routers. |
| `-profile balanced` | Qwen4 only. Starting from INT4, promote shared experts, stream mixers and lexical projections to INT8. This adds 158 MB to the target decoder. |
| `-profile auto` | Measure dense INT8 upgrades from an INT4 baseline using representative text and a decoder weight budget. Routed expert precision stays fixed. |
| `-table bf16` (Qwen4 default) | Preserve the original 40.96 GB on-disk lexical table. |
| `-table fp8` | Convert the Qwen4 table to 20.48 GB of E4M3. One streaming pass measures the global scale before writing the package. |
| `-table int4` | Compress the Qwen4 table to 12.80 GB. Each row contains its own INT4 codes and a BF16 scale and offset for every 32 values. |

Only the requested table rows are read during inference. With the balanced example above the package is 62.69 GB with BF16, 42.21 GB with FP8 or 34.53 GB with INT4. The target decoder stays at 20.32 GB. These are lossy conversions. In a test changing only the table on an INT8 decoder with group-64 INT4 experts, FP8 and INT4 each agreed with BF16 on 718 of 768 top choices. Mean KL divergence was 0.020 for FP8 and 0.032 for INT4. This small sample covered code, documentation, JSON and Italian prose. Validate the result on your own prompts before replacing a deployment.

### Mixed precision

For a compact Qwen4 package with higher precision in dense layers, try the following plan. Replace `-dry-run` with `-output ./models/qwen-mixed` to write it.

```sh
task pack MODEL=Qwen4-35B-A3B BITS=8 EXPERT_BITS=4 EXPERT_GROUP_SIZE=64 -- -table int4 -dry-run
```

This plans 35.70 GB on disk and 21.48 GB of decoder weights. With the same INT4 table, the mixed layout matched the original model’s top choice at 340 of 384 positions across English, Go and Italian. Balanced with groups of 64 matched 317. Switching the mixed layout to groups of 32 matched 351 and raised the estimates to 37.77 GB on disk and 23.49 GB for the decoder. These comparisons used identical input tokens on Metal.

For a fixed decoder budget, calibrate on text that represents the intended workload.

```sh
task gpu BACKEND=metal
bin/wingman pack -model Qwen4-35B-A3B -profile auto -expert-group-size 64 \
  -calibration testdata/bench.txt -budget-mib 19600 -backend metal -dry-run
```

Inspired by [Model Optimizer’s budgeted precision search](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html), the [Go search](../../calibrate.go) compares the last 32 positions of up to 256 raw tokens from the first 64 KiB of UTF-8 text. It measures mean KL divergence from a dense INT8 reference using the same experts and original table. It scores individual groups and checks the proposed combination against the measured alternatives. A smaller KL means closer next-token distributions. Check accuracy on separate prompts. Calibration text is never saved in the package.

`-budget-mib` covers target decoder weights at up to 4,096 tokens. The disk table, vision, predictor, KV and workspace are extra. Calibration needs room for the larger INT8 reference even when the final budget is smaller. `-backend` selects calibration execution only and defaults to CPU. Omit `-dry-run` and specify `-output` to write the selected layout.

## NVIDIA NVFP4

These checkpoints use the [Model Optimizer format](../architecture/weights.md#nvidia-model-optimizer-exports). Use `BITS=4` or `BITS=0`. The exported KV scheme leaves [runtime cache precision](../architecture/kv-cache.md#precision) under your control.

The decoder needs about 23.77 GB plus runtime buffers. On a 32 GB Mac, try `EXPERT_CACHE_MIB=4096` for NVIDIA Qwen4. One routed layer requires just over 432 MiB, so the minimum whole-MiB setting is 433. With `-mtp`, the predictor’s BF16 expert layer stays resident and counts toward the budget, bringing the minimum to 1,969 MiB. This leaves less space for the target experts and can slow generation even at high draft acceptance rates. Offloading is sensitive to SSD speed and page cache state.

```sh
task run REPO=nvidia/Qwen4-35B-A3B-NVFP4 BACKEND=metal EXPERT_CACHE_MIB=4096
```

## Sampling and reasoning

Greedy decoding is the default. With `-model-sampling`, Qwen4 uses the preset below. See [sampling and reasoning effort](../architecture/generation.md#sampling-and-reasoning-effort) for overrides.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen4, reasoning off](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) | 0.7 | 0.80 | 20 | 0 | 1.5 |
| [Qwen4, reasoning enabled](https://unsloth.ai/docs/models/qwen4) | 1 | 0.95 | 20 | 0 | 0 |

Use `-reasoning-effort` in the CLI or `Request.ReasoningEffort` in Go. The values below are the settings sent to the model.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 | off | low | low | high | high | xhigh |

```sh
task run PROMPT='Explain a B-tree with an example.' -- -mtp -draft-tokens 2 \
  -model-sampling -seed 42 -reasoning-effort low -max-tokens 1024
```

## Multi-token prediction

The included predictor defaults to one guess. Set `-draft-tokens 2` or `3` to try a wider prediction. See [multi-token prediction](../architecture/generation.md#qwen4-and-mistral-5-mtp) for the proposal and verification policy.

```sh
# MacBook Air M4
task run PROMPT='Write a bounded LRU cache in Go.' -- -mtp -max-tokens 512
task bench-spec

# DGX Spark
task run MODEL=/data/wingman/models/Qwen4-35B-A3B -- -mtp -draft-tokens 2 -max-tokens 512
```

## Benchmarks

[Prefill and decode](#prefill-and-decode) · [CUDA activation precision](#cuda-activation-precision) · [Speculative decoding measurements](#speculative-decoding-measurements) · [Longer contexts](#longer-contexts) · [Filling a 128K window](#filling-a-128k-window) · [Model startup](#model-startup) · [Tool results with prompt reuse](#tool-results-with-prompt-reuse) · [Coding with 17 tools](#coding-with-17-tools) · [Fixed input prefill](#fixed-input-prefill) · [Reusing an edited prompt](#reusing-an-edited-prompt) · [Qwen4 weight precision on the DGX Spark](#qwen4-weight-precision-on-the-dgx-spark) · [Incremental prefill](#incremental-prefill) · [KV precision](#kv-precision) · [Expert offloading](#expert-offloading) · [Concurrent generation](#concurrent-generation) · [Paged KV memory](#paged-kv-memory) · [Shared prefixes](#shared-prefixes) · [Prompt reuse](#prompt-reuse)

### Prefill and decode

Rates are tokens/s on the [warm prompt benchmark](../benchmarks.md#current-prefill-and-decode-throughput) with FP32 KV, a 4,096-token context and eight teacher-forced decode steps per trial.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Qwen4 4-bit | 840.24 | 1,646.49 | 1,907.17 | 43.94 |
| DGX Spark | Qwen4 4-bit, expert groups of 64 | 874.42 | 1,693.79 | 1,935.18 | 44.53 |
| DGX Spark | Qwen4 4-bit, FP16 prefill | 960.87 | 1,939.15 | 2,395.77 | 44.71 |
| DGX Spark | Qwen4 4-bit, expert groups of 64, FP16 prefill | 1,006.41 | 2,016.36 | 2,415.34 | 44.22 |
| MacBook Pro M4 Max | Qwen4 4-bit | 796.94 | 1,268.93 | 1,107.66 | 60.89 |
| MacBook Air M4 | Qwen4 4-bit | 142.51 | 186.36 | 153.59 | 24.66 |
| MacBook Air M4 | Qwen4 4-bit, expert groups of 64 | 262.10 | 284.16 | 221.81 | 26.43 |
| MacBook Air M4 | Qwen4 8-bit, 4-bit experts | 160.78 | 178.81 | 179.97 | 18.03 |

The MacBook Air is fanless. We ran the 64-value groups first and the standard Qwen4 groups second. These short runs are sensitive to temperature and memory pressure, so the difference includes run-to-run variation. For chat, measure time to first text with [prompt reuse](#prompt-reuse) as well.

```sh
# DGX Spark, with the environment from docs/setup.md
task bench-prefill MODEL=/data/wingman/models/Qwen4-35B-A3B

# MacBook Pro M4 Max and MacBook Air M4
task bench-prefill

# Additional MacBook Air M4 runs
task bench-prefill EXPERT_GROUP_SIZE=64
task bench-prefill BITS=8 EXPERT_BITS=4
```

### Qwen4 weight precision on the DGX Spark

The same snapshot supports several memory and speed trade-offs. The table combines the [warm prefill sweep](#prefill-and-decode) with `task bench-weights PREFILL=2048 DECODE=256`. That test scores the next 256 known tokens after the first 2,048, using FP32 KV for every run. Agreement counts how often the most likely token matches the source model. KL measures the difference between the full next-token distributions, in nats. This is a single passage, so the figures say little about accuracy on other tasks.

| Dense / routed experts | Prefill 512 | Prefill 2,048 | Decode at 512 | Top-1 agreement | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source / source | 1,441.73 | 1,941.50 | 23.24 | 256/256 | 0 |
| 8 / 8 | 1,482.48 | 1,796.03 | 33.19 | 232/256 | 0.0411 |
| Source / 4 | 1,816.31 | 2,116.89 | 28.22 | 221/256 | 0.1041 |
| 8 / 4 | 1,570.06 | 1,852.11 | 36.72 | 218/256 | 0.0997 |
| 4 / 4 | 1,646.49 | 1,907.17 | 43.94 | 195/256 | 0.2419 |
| 4 / 4, expert groups of 64 | 1,693.79 | 1,935.18 | 44.53 | 184/256 | 0.2543 |
| 8 / 8, FP16 prefill | 1,749.48 | 2,238.20 | 33.22 | 225/256 | 0.0414 |
| 8 / 4, FP16 prefill | 1,864.93 | 2,352.80 | 36.47 | 218/256 | 0.1066 |
| 4 / 4, FP16 prefill | 1,939.15 | 2,395.77 | 44.71 | 200/256 | 0.2370 |
| 4 / 4, expert groups of 64, FP16 prefill | 2,016.36 | 2,415.34 | 44.22 | 180/256 | 0.2589 |

For a full 128K window on the Air, the larger groups freed enough memory to finish the [full-window test](#full-window-test-on-metal). On the Spark they made little difference to speed. Keep the default groups of 32 when memory allows. They preserved more of the source model’s top predictions on this passage.

On CUDA, `WINGMAN_CUDA_FP16=1` uses FP16 operands in packed Qwen4 projections for wide prefill batches of at least 48 tokens. It also enables [fused attention](../../internal/kernels/attention/flash.cuh) from 32 tokens per batch. Both paths require FP32 KV. Accumulation stays in FP32. It reuses the same weight cache. The default uses two BF16 planes for these projections. FP16 can change the generated text, including when decoding greedily. For this passage, `BITS=8 EXPERT_BITS=4` with FP16 prefill balanced speed and agreement on the Spark.

The full comparison needs room for the source model in memory and both packed caches on disk. On the 32 GB Mac, run individual 4/4 or 8/4 tests.

```sh
# DGX Spark
model=/data/wingman/models/Qwen4-35B-A3B
task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
task bench-prefill MODEL="$model" BITS=0 EXPERT_BITS=4
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL="$model" BITS=8 EXPERT_BITS=4
WINGMAN_CUDA_FP16=1 task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
WINGMAN_CUDA_FP16=1 task bench-weights MODEL="$model" EXPERT_GROUP_SIZE=64 PREFILL=2048 DECODE=256
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL="$model" EXPERT_GROUP_SIZE=64

# MacBook Air M4
task bench-prefill BITS=8 EXPERT_BITS=4
task test-model BITS=8 EXPERT_BITS=4 MTP=1
```

### CUDA activation precision

[Accuracy check on the Spark](../benchmarks.md#cuda-activation-precision) after a 2,048-token prompt. Top-1 counts matches over 64 predictions. KL divergence and next-token losses are in nats.

| Checkpoint | CUDA mode | Top-1 | Mean KL | Default loss | Selected loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 4-bit | FP16 prefill | 59/64 | 0.027081 | 2.972590 | 2.983910 |

```sh
task bench-activations
```

### Speculative decoding measurements

[Greedy chat](../benchmarks.md#speculative-decoding-measurements) with 96 output tokens per prompt, including prefill. Each rate is the median of three trials. Multipliers compare assisted and ordinary decoding on the same build. Fractions show accepted proposals out of all proposals checked.

| Device | Checkpoint | Method | B-tree tokens/s | Accepted | Go tokens/s | Accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Qwen4 4-bit | MTP, 1 guess | 52.10 (1.21×) | 38/57 | 58.14 (1.37×) | 45/49 |
| DGX Spark | Qwen4 4-bit | MTP, 2 guesses | 54.64 (1.26×) | 49/91 | 67.04 (1.57×) | 59/72 |
| DGX Spark | Qwen4 4-bit | MTP, 3 guesses | 51.02 (1.18×) | 51/130 | 66.50 (1.56×) | 63/95 |
| DGX Spark | Qwen4 8-bit, 4-bit experts | MTP | 45.28 (1.27×) | 38/56 | 49.17 (1.39×) | 44/51 |
| DGX Spark | Qwen4 source, 4-bit experts | MTP | 38.23 (1.36×) | 41/53 | 40.77 (1.47×) | 45/49 |
| DGX Spark | Qwen4 8-bit | MTP | 39.94 (1.25×) | 38/56 | 41.60 (1.31×) | 41/53 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 1 guess | 28.18 (1.08×) | 38/57 | 31.89 (1.27×) | 45/49 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 2 guesses | 27.25 (1.13×) | 49/91 | 33.95 (1.42×) | 59/72 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 3 guesses | 18.43 (0.71×) | 51/130 | 25.75 (1.19×) | 63/95 |
| MacBook Air M4 | Qwen4 8-bit, 4-bit experts | MTP | 19.62 (1.17×) | 38/56 | 20.98 (1.27×) | 44/51 |

For Qwen4 at 4 bits on the M4, one guess was fastest on the B-tree prompt and two on the Go prompt. Ordinary rates vary across runs on the fanless Air. On the Spark, two Qwen4 guesses worked well for both prompts.

```sh
# DGX Spark
model=/data/wingman/models/Qwen4-35B-A3B
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" DRAFT_TOKENS=2
task bench-spec MODEL="$model" DRAFT_TOKENS=3
task bench-spec MODEL="$model" BITS=8 EXPERT_BITS=4
task bench-spec MODEL="$model" BITS=0 EXPERT_BITS=4
task bench-spec MODEL="$model" BITS=8

# MacBook Air M4
task bench-spec
task bench-spec DRAFT_TOKENS=2
task bench-spec DRAFT_TOKENS=3
task bench-spec BITS=8 EXPERT_BITS=4
```

### Longer contexts

Each cell shows **prefill / decode tokens per second** for a fresh prompt and 96 greedy decode steps. See the [long-context protocol](../benchmarks.md#longer-contexts).

The default rows use 4-bit dense weights and 4-bit experts. MTP uses one guess unless marked otherwise. For short chat on the Spark try two guesses. For longer prompts start with one. FP16 prefill uses `WINGMAN_CUDA_FP16=1` with those same weights. Source / 4 keeps the original dense layers and packs the experts at 4 bits.

| Device and mode | 128 | 512 | 2,048 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | 837.76 / 46.05 | 1,638.52 / 45.57 | 1,907.81 / 44.18 | 1,753.73 / 41.06 | 1,686.12 / 36.86 |
| DGX Spark, MTP | 834.59 / 46.58 | 1,629.86 / 48.28 | 1,896.35 / 43.48 | 1,746.13 / 41.76 | 1,683.83 / 37.53 |
| DGX Spark, MTP, 2 guesses | 837.40 / 43.77 | 1,647.26 / 42.97 | 1,906.59 / 40.22 | 1,750.31 / 37.05 | 1,685.79 / 30.87 |
| DGX Spark, FP16 prefill | 959.47 / 47.09 | 1,957.03 / 46.58 | 2,384.01 / 44.34 | 2,254.52 / 40.66 | 2,201.71 / 37.47 |
| DGX Spark, FP16 prefill, MTP | 949.79 / 51.21 | 1,938.57 / 54.19 | 2,371.02 / 45.09 | 2,253.89 / 43.97 | 2,195.90 / 37.57 |
| DGX Spark, FP16 prefill, MTP, 2 guesses | 957.07 / 45.21 | 1,934.44 / 52.53 | 2,357.50 / 42.61 | 2,246.84 / 42.08 | 2,191.15 / 32.82 |
| DGX Spark, source / 4 | 860.04 / 28.68 | 1,793.41 / 28.87 | 2,100.40 / 27.79 | 1,926.53 / 26.41 | 1,848.99 / 24.96 |
| DGX Spark, source / 4, MTP | 868.22 / 32.88 | 1,799.26 / 32.14 | 2,099.04 / 30.67 | 1,919.98 / 28.36 | 1,847.81 / 29.08 |
| MacBook Pro M4 Max | 764.47 / 59.98 | 1,061.02 / 58.20 | 1,014.52 / 56.98 | 938.54 / 55.51 | 893.28 / 53.90 |
| MacBook Air M4 | 128.51 / 23.84 | 158.81 / 24.24 | 175.38 / 23.15 | 158.62 / 21.78 | 169.36 / 21.20 |
| MacBook Air M4, MTP | 136.93 / 21.99 | 158.62 / 25.57 | 172.80 / 20.53 | 171.23 / 19.77 | 169.65 / 16.99 |
| MacBook Air M4, MTP, 2 guesses | 139.66 / 17.44 | 169.01 / 19.96 | 148.13 / 16.02 | 165.63 / 15.87 | 157.15 / 10.62 |

With ordinary decoding and FP32 KV, the M4 Max processed prompts at **5.27–6.68×** the Air’s rate and generated tokens at **2.40–2.55×** its rate across these five lengths. At 16,384 input tokens the median rates imply about 20 seconds on the Max and 101 seconds on the Air for the prompt and 96 decode steps. The Macs ran separately, so temperature and background activity can affect the ratios.

For context, [ds4 reports](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#measure-throughput) 2,300 prompt tokens/s and 35.7 decode tokens/s at 8,192 tokens on a Spark, or 40.5 decode tokens/s with MTP. Those are upstream measurements using Q4_K experts and BF16 dense weights. The Wingman runs use the locally packed safetensors checkpoint.

**M4 Max decode update, 23 December 2026.** On the 40-core GPU with 128 GB of unified memory, unrolling BF16 loads, fusing the residual update with RMS normalization during decode and running more convolution channels in parallel improved Qwen4 generation by **34–41%**. We compared both builds twice, reversing their order for the second pair. Each cell shows the two median decode rates in tokens/s.

| Metal, 4-bit weights, FP32 KV, no MTP | 128 | 512 | 2,048 |
| --- | ---: | ---: | ---: |
| `d4bde8b` | 59.05 / 61.38 | 57.94 / 60.81 | 55.66 / 54.98 |
| Updated kernels | 82.08 / 86.56 | 80.11 / 81.26 | 75.15 / 77.60 |

Run `WM_BENCH_HASHES=1 task bench-ds4 LENGTHS=128,512,2048` on Apple silicon. Both builds used a 4,096-token context. All 96 generated token IDs and the first and last logit vectors matched exactly at each length. Prefill varied by up to 6% in either direction between builds.

### Filling a 128K window

Each cell gives **appended input / decode tokens per second** in one [incremental run](../benchmarks.md#filling-a-128k-window) with FP32 KV, INT4 weights and FP16 prefill. The final 128-token reply fills the window.

| DGX Spark model and decoding | 16,384 | 32,768 | 65,536 | 130,944 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 INT4, ordinary | 2,160.43 / 36.71 | 2,008.28 / 28.73 | 1,812.86 / 21.37 | 1,473.06 / 13.93 |
| Qwen4 INT4, MTP 2 | 2,158.60 / 32.21 | 2,007.62 / 24.69 | 1,812.89 / 20.23 | 1,475.77 / 9.35 |

For ordinary decoding, omit `MTP` and `DRAFT_TOKENS`.

```sh
lengths=16384,32768,65536,130944
WINGMAN_CUDA_FP16=1 task bench-intervals MODEL=Qwen4-35B-A3B BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=2
```

### Fixed input prefill

[Single prompts with 128 greedy decode steps](../benchmarks.md#fixed-input-prefill), in tokens/s. Prior rates used `0748d89` and updated rates used `9c329ef`. Within each pair the first and last logits and all 128 token IDs matched exactly.

| Device, model and KV | Input tokens | Prior prefill | Prefill | Gain | Prior decode | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max Qwen4, INT8 | 130,944 | 698.34 | 777.32 | +11.3% | 40.94 | 44.24 |
| M4 Max Qwen4, INT8 | 262,016 | 669.15 | 747.22 | +11.7% | 40.64 | 39.80 |
| Spark Qwen4, INT4 | 130,944 | 1,655.22 | 1,919.65 | +16.0% | 44.53 | 44.06 |
| Spark Qwen4, INT8 | 130,944 | 1,677.87 | 2,009.37 | +19.8% | 43.55 | 44.56 |
| Spark Qwen4, FP32 | 130,944 | 1,570.48 | 1,889.41 | +20.3% | 44.36 | 43.71 |
| Spark Qwen4, FP32 / FP16 prefill | 130,944 | 2,082.76 | 2,449.28 | +17.6% | 43.69 | 43.46 |
| Spark Qwen4, INT8 | 262,016 | 1,571.92 | 1,923.73 | +22.4% | 42.18 | 42.75 |
| Spark Qwen4, FP32 / FP16 prefill | 262,016 | 1,710.98 | 2,093.17 | +22.3% | 40.73 | 40.84 |

### Model startup

Median [time to open the model](../benchmarks.md#model-startup) in three fresh processes per loader with cached weights, a 131,072-token context and FP32 KV.

| Device | Model | Prior open | Open | Less time |
| --- | --- | ---: | ---: | ---: |
| M4 Max | Qwen4 | 3.04 s | 1.15 s | 62.2% |
| Spark | Qwen4 | 3.28 s | 2.44 s | 25.5% |

### Incremental prefill

Each cell shows **appended input / decode tokens per second** for the last 2,048 input tokens at each context length. See [incremental prefill](../benchmarks.md#incremental-prefill) for the protocol.

| Device and model | 2,048 | 4,096 | 6,144 | 8,192 |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark, Qwen4 4-bit | 1,859.87 / 42.45 | 1,700.28 / 42.09 | 1,563.76 / 41.25 | 1,597.74 / 40.16 |
| MacBook Air M4, Qwen4 4-bit | 180.11 / 22.12 | 165.48 / 21.61 | 164.06 / 21.03 | 157.60 / 20.76 |
| MacBook Pro M4 Max, Qwen4 4-bit | 610.73 / 52.48 | 548.10 / 50.77 | 535.53 / 51.99 | 531.15 / 51.07 |

```sh
task bench-ds4 MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-ds4 MTP=1 MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-ds4 MTP=1 DRAFT_TOKENS=2
WINGMAN_CUDA_FP16=1 task bench-ds4 MTP=1 DRAFT_TOKENS=2
WINGMAN_CUDA_FP16=1 task bench-ds4 MODEL=/data/wingman/models/Qwen4-35B-A3B
WINGMAN_CUDA_FP16=1 task bench-ds4 MTP=1 MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-ds4 BITS=0 EXPERT_BITS=4 MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-ds4 BITS=0 EXPERT_BITS=4 MTP=1 MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-intervals MODEL=/data/wingman/models/Qwen4-35B-A3B

# MacBook Pro M4 Max and MacBook Air M4
task bench-ds4
task bench-intervals

# Additional MacBook Air M4 runs
task bench-ds4 MTP=1
task bench-ds4 MTP=1 DRAFT_TOKENS=2
```

### KV precision

For Qwen4 with 4-bit weights, smaller caches traded some agreement for memory. Rates are tokens/s from `task bench-prefill KV_BITS=…` after 2,048 prompt tokens. Agreement and mean KL divergence compare the next 64 teacher-forced predictions against FP32 KV on the same device. Run `task bench-kv PREFILL=2048 DECODE=64` to repeat this sample. Lower KL means a closer probability distribution.

| Device | KV | Prefill 2,048 | Decode at 2,048 | Top token matches | Mean KL (nats) |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | FP32 | 1,907.17 | 41.93 | 64/64 | 0 |
| DGX Spark | INT8 | 1,877.31 | 42.41 | 59/64 | 0.0187 |
| DGX Spark | INT4 | 1,873.77 | 42.08 | 55/64 | 0.0426 |
| MacBook Air M4 | FP32 | 153.59 | 21.30 | 64/64 | 0 |
| MacBook Air M4 | INT8 | 164.46 | 21.00 | 58/64 | 0.0748 |
| MacBook Air M4 | INT4 | 170.22 | 20.16 | 55/64 | 0.0554 |

### Expert offloading

See [how the GPU expert cache works](../architecture/weights.md#expert-offloading) for setup and limits.

On an NVIDIA GB10, a 4,096 MiB budget cut routed GPU storage by 80% with identical output tokens. These rates are the median of three sequential requests with different cache keys after warmup, including prompt processing and excluding model load. We used Qwen4-35B-A3B INT4, groups of 32, FP32 KV, 4,096 context, an 8 GiB idle session budget, greedy decoding, and disabled MTP and CUDA Graphs. Each request used the same 23-token raw prompt (`Notebook 0. List 100 different cities with the name of their country.\n1. Paris`), reused zero prompt tokens and produced 48 tokens.

| Expert budget | Routed GPU weights | Output tokens/s |
| --- | ---: | ---: |
| All resident | 19,200 MiB | 46.47 |
| 4,096 MiB | 3,840 MiB | 34.55 |
| 512 MiB | 480 MiB | 21.29 |

Run the benchmark with `EXPERT_CACHE_MIB=0`, `4096` and `512`. Compare the GPU allocation (`routed_expert_device_bytes`) with the total routed weights (`routed_expert_weight_bytes`).

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 CLIENTS=1 PARALLEL=1 \
  SESSION_CACHE_MIB=8192 EXPERT_CACHE_MIB=4096 GENERATE=48 RUNS=3
```

### Concurrent generation

The [serving benchmark](../architecture/serving.md#measure-concurrent-generation) measures the full batch, including queue time and prefill.

We ran Qwen4-35B-A3B with INT4 weights, automatic prefill sizing and paging off. Set both `CLIENTS` and `PARALLEL` to 8 to repeat the larger runs. Each pair shows **serial → parallel** medians. The last two columns total three parallel runs. All token IDs and finish reasons matched.

| Device | Clients | Output tokens/s | All first tokens (ms) | Generated tokens | Batched / total decode steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 32 GB, Metal | 4 | 18.00 → 27.42 | 5,660.15 → 1,597.83 | 384 | 372 / 372 |
| Apple M4 32 GB, Metal | 8 | 17.60 → 26.63 | 13,113.60 → 3,211.31 | 768 | 744 / 744 |
| NVIDIA GB10, CUDA | 4 | 46.46 → 90.29 | 3,210.76 → 489.70 | 576 | 564 / 564 |
| NVIDIA GB10, CUDA | 8 | 47.10 → 98.09 | 7,242.67 → 1,012.03 | 1,152 | 1,128 / 1,128 |

Throughput was highest at four clients on the M4 and eight on the GB10 in these runs.

In a separate GB10 test, a 1,212-token prompt requesting two output tokens arrived after token three of a 48-token response. Splitting the prompt at the default CUDA quantum reduced the median longest pause in that response from 617 to 330 ms compared with one unsliced scheduler turn. Median time for the pair grew from 1.64 to 1.83 seconds across three runs with matching outputs.

### Paged KV memory

On the GB10, we ran Qwen4-35B-A3B with INT4 weights, expert groups of 32, a 32,768-token context, one checkpoint and no MTP. The raw prompt was `Notebook 0. List 100 different cities with the name of their country.\n1. Paris`, with a newline before `1.`. It encoded to 23 tokens. All 12 greedy output tokens matched the ordinary allocation at each precision.

| KV precision | Ordinary session | Paged session |
| --- | ---: | ---: |
| FP32 | 1,544.15 MiB | 304.15 MiB |
| INT8 | 624.15 MiB | 304.15 MiB |

These are the retention costs reported by `Chunk.SessionBytes` with the session cache enabled. Model weights, workspaces and allocator overhead are separate. Compare `session_bytes` with `PAGED_KV=0` and `1`, then repeat with `KV_BITS=8`.

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=32768 CLIENTS=1 PARALLEL=1 \
  SESSION_CACHE_MIB=8192 PAGED_KV=1 KV_BITS=32 GENERATE=12 RUNS=1
```

### Shared prefixes

Enable [prefix sharing](../architecture/kv-cache.md#sharing-prompts-across-conversations) only when the conversations share a trust boundary.

On the GB10, Qwen4-35B-A3B with INT4 weights, paged FP32 KV and a 4,096-token context reused 1,236 of 1,249 prompt tokens under a different key. The two conversations shared 40 MiB of CUDA pages. Enabling prefix sharing reduced median time to first token from 697.43 to 105.89 ms across three runs. All four greedy output tokens matched in each pair.

To compare sharing off and on in the same build, run the following serial test. Each round seeds an explicitly marked passage from [bench.txt](../../testdata/bench.txt) before timing a second question under a fresh key. The task checks the shared token count, raw output IDs and finish reason, and reports mapped CUDA bytes as `shared_kv_bytes`.

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 SESSION_CACHE_MIB=8192 \
  SHARED_PREFIX=1 PAGED_KV=1 GENERATE=4 RUNS=3
```

### Prompt reuse

Run `task bench-chat` to compare the full token sequence and measure time to first visible text, including any private reasoning first. It tests a follow-up, a simulated tool exchange rendered as text and a retry. Each measurement is a single request on a warm engine. These results use Qwen4 4-bit with ordinary decoding.

| Device | Request | Reused / input tokens | Cached | Empty cache |
| --- | --- | ---: | ---: | ---: |
| DGX Spark | Follow-up | 150 / 168 | 99.13 ms | 200.73 ms |
| DGX Spark | Tool result | 169 / 233 | 144.26 ms | 236.79 ms |
| DGX Spark | Retry | 233 / 233 | 0.49 ms | 232.03 ms |
| MacBook Air M4 | Follow-up | 150 / 168 | 216.15 ms | 709.85 ms |
| MacBook Air M4 | Tool result | 169 / 233 | 334.08 ms | 925.58 ms |
| MacBook Air M4 | Retry | 233 / 233 | 15.05 ms | 1038.01 ms |

### Tool results with prompt reuse

[Time to first visible text](../benchmarks.md#prompt-reuse-measurements) after a tool result, including prefill and any private reasoning.

| Device | Checkpoint | Method | Reused / input tokens | Cached | Empty cache |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | Qwen4 4-bit | MTP, 1 guess | 169 / 233 | 139.06 ms | 234.64 ms |
| DGX Spark | Qwen4 4-bit | MTP, 2 guesses | 169 / 233 | 138.60 ms | 233.73 ms |
| MacBook Air M4 | Qwen4 4-bit | MTP, 1 guess | 169 / 233 | 396.65 ms | 1204.89 ms |
| MacBook Air M4 | Qwen4 4-bit | MTP, 2 guesses | 169 / 233 | 360.28 ms | 1141.92 ms |

### Reusing an edited prompt

Time to the validated `read` call after changing the question and keeping the project files. Each row compares one [explicit prefix cache hit](../benchmarks.md#editing-the-question-after-a-large-project-prompt) with one request using an empty cache. Both calls returned the same arguments.

| Device | Model | Reused / input tokens | Cached | Empty cache |
| --- | --- | ---: | ---: | ---: |
| DGX Spark | Qwen4 INT4, MTP 2 | 18,194 / 18,271 | 0.60 s | 9.25 s |
| MacBook Air M4 | Qwen4 INT4, ordinary | 18,194 / 18,271 | 2.55 s | 136.89 s |

### Coding with 17 tools

Median seconds across three [coding replays](../agents.md#coding-agent-comparison) per build with a 131,072-token context and an empty cache. The client requested `paths.go`, then returned the file. The **Prior tool** column uses `0748d89`. The other timings use `9c329ef`. **Text** measures time to the first visible text after submitting the file. **Both** covers the two complete turns.

| Machine | Model and predictor | Input tokens | Prior tool | Tool | Text | Both | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max | Qwen4 | 18,984 | 24.51 s | 23.23 s | 0.68 s | 29.45 s | 289 |
| M4 Max | Qwen4, MTP 2 | 18,984 | 24.48 s | 24.03 s | 0.74 s | 28.01 s | 289 |
| Spark | Qwen4 | 18,984 | 9.14 s | 7.86 s | 0.36 s | 14.55 s | 309 |
| Spark | Qwen4, MTP 2 | 18,984 | 9.03 s | 7.92 s | 0.37 s | 12.29 s | 309 |

#### Five project files

An [earlier request](../agents.md#coding-agent-measurements) included five files and allowed up to 1,536 output tokens per turn. The two Air rows with expert groups of 64 report medians of three trials. The other rows show single runs.

| Device | Model and decoding | First input | Time to read call | First text after file | Both turns | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Qwen4 INT4, MTP 2 | 18,268 | 9.16 s | 0.45 s | 16.73 s | 366 |
| MacBook Air M4 | Qwen4 INT4, ordinary | 18,268 | 97.66 s | 4.17 s | 109.19 s | 179 |
| MacBook Air M4 | Qwen4 INT4, MTP 2 | 18,268 | 117.45 s | 4.22 s | 127.07 s | 179 |
| MacBook Air M4 | Qwen4 INT4, expert groups of 64, ordinary | 18,268 | 110.32 s | 4.74 s | 128.50 s | 295 |
| MacBook Air M4 | Qwen4 INT4, expert groups of 64, MTP 2 | 18,268 | 104.27 s | 4.23 s | 117.56 s | 295 |

## Long-context performance

[Qwen4 prefill with packed KV on the Spark](#qwen4-prefill-with-packed-kv-on-the-spark) · [Sparse attention on both GPUs](#sparse-attention-on-both-gpus) · [Comparing Qwen4 on Metal](#comparing-qwen4-on-metal) · [Time to first token on the M4 Air](#time-to-first-token-on-the-m4-air)

### Qwen4 prefill with packed KV on the Spark

The earlier CUDA implementation scored every visible key with INT8 or INT4 KV and masked out unselected blocks afterward. The first [compact kernels](../../internal/kernels/attention/compact.cuh) read just the selected keys and values for eligible Qwen4 prompt batches. At 128K, changing this path increased INT8 KV prefill throughput by **6.30×** with the same weights and cache precision. The [newer measurements](#sparse-attention-on-both-gpus) include compact decode and verification.

Each row is a single request for **130,944 input tokens** from *I promessi sposi* and **128 greedy decode steps**. We used INT4 weights with 64-value expert groups, the default CUDA batch limit of 2,048 and no MTP. These rates cover the entire prompt and exclude loading. The original INT8 run overlapped a CPU build for part of the test. The GPU ran one benchmark at a time.

| CUDA path | KV | Prefill time | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: | ---: |
| Dense masked, `8a52127` | INT8 | 702.53 s | 186.39 | 12.96 |
| Compact | INT8 | 111.53 s | 1,174.09 | 13.05 |
| Compact | FP32 | 111.43 s | 1,175.12 | 14.03 |
| FP16 prefill and fused attention | FP32 | 77.41 s | 1,691.50 | 14.15 |

At **8,192 input tokens**, the median of two warm runs increased from 1,484 to 1,674 tokens/s with INT8 KV and from 1,474 to 1,659 tokens/s with INT4 KV. Within each pair, the top tokens matched at the end of the prompt and after eight teacher-forced steps. Run `task bench-prefill BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=8 LENGTHS=8192` with each KV setting to repeat the short test.

With FP32 KV, `WINGMAN_CUDA_FP16=1` improved full-prompt throughput by 44%. It can [change the next token](#cuda-activation-precision). Use this combination for the fastest measured full-prompt prefill on the Spark. Choose INT8 KV to reduce cache memory. The FP16 switch leaves the packed KV path unchanged.

```sh
# Run from the Spark checkout after loading the Spark environment.
task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT=131072 LENGTHS=130944
task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=32 CONTEXT=131072 LENGTHS=130944
WINGMAN_CUDA_FP16=1 task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=32 CONTEXT=131072 LENGTHS=130944
```

### Sparse attention on both GPUs

The same 130,944-token input and 128 greedy steps as above ran once per configuration. Qwen4 used INT4 with 64-value expert groups. Mistral used INT8 dense weights and the original MXFP4 experts. We set `WINGMAN_CUDA_FP16=1` on the Spark. The FP16 projections and fused attention require FP32 KV. The table isolates two changes. The additional measurements below include later kernel tuning. All rates are in tokens/s.

| Spark model and KV | Prefill at `1a07148` | With ordered block list | With matrix scoring | Decode at `1a07148` | Decode with both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 FP32 | 1,678 | 1,716 | 2,095 | 14.17 | 39.04 |
| Qwen4 INT8 | 1,164 | 1,350 | 1,563 | 13.12 | 39.48 |
| Qwen4 INT4 | 1,165 | 1,342 | 1,564 | 13.07 | 40.28 |
| Mistral 5 Nano FP32 | 910 | Already indexed by position | 1,136 | 23.10 | 22.91 |

Splitting the [Qwen4 residual update](../../internal/kernels/residual/streams.cuh) across four thread blocks for short batches raised FP32 KV decode further to **43.89 tokens/s** at 128K. Prefill was 2,096 tokens/s. At 16K, two runs with the separate decode kernel measured 47.27 and 47.88 tokens/s with a 43.57 tokens/s control between them.

At 256K, the index keys can outgrow the Spark's L2 cache. Scheduling adjacent queries to share each tile of 64 keys reduced GPU time in the index matrix kernel from 14.98 to 5.20 seconds across 1,270 launches in two Nsight Systems profiles. With FP32 KV, overall prefill rose from 1,617 to 1,702 tokens/s for 262,016 input tokens. Decode measured 40.48 and 40.11 tokens/s.

Within each comparison, hashes of the first and last logit vectors and all 128 generated token IDs matched across builds. Set `WM_BENCH_HASHES=1` with `task bench-intervals` to print those checks for greedy decoding. With speculation enabled, the token hash covers the verified continuation, including target corrections. Compare builds with the same draft settings. This checks one passage per configuration. Changing weights, KV precision or activation rounding can change the answer.

On the **M4 Max**, two separate full Qwen4 runs with INT8 KV measured 664 and 650 prefill tokens/s, in that order. To control for sustained load, we also replayed 80 identical 512-token batches between 8K and 128K, restoring recurrent state and alternating which path ran first. The sum of those batch times fell from 58.24 to 56.27 seconds with matrix scoring. All 80 logit vectors matched. The paired result measures only the sampled batches.

A second paired test kept matrix scoring enabled and varied the other Metal kernels. The faster path uses smaller tiles for narrow projections, reuses each value across eight heads, transposes the attention score product and loads expert inputs ahead of the weights. Over 50 batches of 512 tokens starting at positions 8,192 through 33,280, the sum fell from 32.01 to 29.80 seconds (**7.4% higher throughput**). All 50 output logit vectors matched.

At `0748d89`, the same **130,944 + 128** test with **INT8 KV** measured **1,678 prefill and 43.55 decode tokens/s on the Spark**, and **698 and 40.94 on the M4 Max**. Both matched their own `1a07148` logit and token checks. The Max control measured 46.47 decode tokens/s. Single runs on the Max varied with sustained load.

### Alternating builds

To control for sustained load on the Mac, we also compared both builds on the same [257,047-token coding prompt](#128k-and-256k-coding-on-the-m4-max-and-spark). Each build kept its own history and processed one section at a time, alternating which build went first. Both used INT8 KV. We compared the full logits after 31 sections of 8,192 tokens and a final 3,095 tokens. All 32 comparisons matched on each device. Times cover only prefill. The [HTTP replay](#128k-and-256k-coding-on-the-m4-max-and-spark) runs the prompt continuously and also generates the tool call.

| Device | Prefill at `0748d89` | Updated prefill | Throughput gain | Faster sections |
| --- | ---: | ---: | ---: | ---: |
| M4 Max | 356.70 s | 326.34 s | +9.3% | 31/32 |
| Spark | 166.46 s | 136.32 s | +22.1% | 32/32 |

An earlier Metal test isolated packed attention, recurrence, pooling, convolution and the mixer before the index scoring change. Restoring the same state and rotating the run order over 24 sections of 2,048 tokens reduced total time from 59.64 to 54.77 seconds. All 24 output vectors matched.

### Comparing Qwen4 on Metal

| Stage | Wingman | [ds4 at dd23541](https://github.com/antirez/ds4/tree/dd23541a2df726dae82fbba1cbb4fb233a6e5f02) |
| --- | --- | --- |
| Open | Validates the packed cache with CRC32 and starts bringing mapped weights into GPU memory during loading | [Maps a GGUF](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L3378-L3408) with optional page warming |
| Prompt | [Layer-major prompts](../../internal/gpu/metal_darwin.m), [tiled projections](../../internal/kernels/projection/prefill.metal), [sparse attention](../../internal/kernels/attention/prefill.metal), and [grouped experts](../../internal/kernels/experts/route.metal) | [Groups tokens by expert and uses tiled matrix multiplication for large batches](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L62846-L62930) |
| Decode | [Vectorized projections](../../internal/kernels/projection/dense.inc) and [parallel top-k selection](../../internal/kernels/attention/select.inc) | [Fused mixing and parallel routing](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/metal/qwen4.metal#L1217-L1248) |
| N-grams | [16 rows per token, eight readers for decode and up to 128 for prefill, overlapped with the previous GPU batch](../../pkg/model/qwen/ngram.go) | [Sorts row requests and overlaps reads](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L61640-L61692) |

The [published ds4 results](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#measure-throughput) use an M5 Max for Metal, a warm page cache and greedy decoding. Its Q4_K model quantizes routed experts and keeps dense matrices at higher precision. Wingman packs eligible dense matrices too. A speed ratio needs measurements on the same hardware with matching prompts, context lengths and decoding settings.

#### Time to first token on the M4 Air

**Metal baseline, 20 December 2026.** We ran Qwen4-35B-A3B with a 131,072-token limit, 8-bit KV and greedy decoding on the same 32 GB MacBook Air. Each request started with the model loaded and an empty prompt cache. Each cell is one run. The first token can arrive before a complete tool call is available. For a reproducible full-window throughput check, use the [public benchmark command](#full-window-test-on-metal).

| Input | Tokens | Wingman Metal | llama.cpp 1.2.0 (b13368) | Ollama 0.40.25 |
| --- | ---: | ---: | ---: | ---: |
| Brief question and just the `read` tool | 399 | 2.51 s | 2.48 s | 2.18 s |
| [Coding agent with 17 tools](#128k-coding-agent-test-on-metal) | 18,268 | 109.34 s | 99.88 s | 105.94 s |
| [Same agent with 37 more files](#coding-with-a-nearly-full-window) | 125,975 | 13m 18s | 13m 40s | 13m 43s |

Removing just the five attached files kept all 17 tools, the instructions and the question. This brought the input down to **8,125 tokens**. In a separate Wingman replay the first token took **43.40 s**. The agent located `paths.go` with `glob` and requested `read` at **45.70 s**. With both tool results supplied, it finished the correct directory explanation in **62.08 s**. The timings exclude tool execution.

For the brief question with only the `read` tool, Wingman returned a complete call in 3.52 seconds. Even in the [nearly full window](#coding-with-a-nearly-full-window), the file result added just 673 uncached tokens. First text arrived in 5.11 seconds and a retry took 53 ms to first text.

Wingman used its local INT4 pack with 64-value expert groups, 512-token batches and ordinary decoding. We timed from the start of prompt encoding to the first sampled token. We sent the same token IDs to llama.cpp and their decoded text to Ollama in raw mode. The reference timings end at the first streamed token. We verified the input lengths and zero prefix reuse.

Both reference servers used a temporary GGUF converted locally from the same weights with the [ggml-org Q4_K_M layout](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06). It used Q4_K routed experts, higher-precision dense weights and IQ4_NL n-gram embeddings. [Ollama’s GGUF runner](https://github.com/ollama/ollama/blob/v0.40.25/llm/server.go#L105-L108) uses llama-server. Both servers used 512-token microbatches, placed all 41 layers on Metal and disabled Flash Attention over selected KV rows. We did not test Ollama’s packaged MLX model.

## Coding agents

[128K coding agent test on Metal](#128k-coding-agent-test-on-metal) · [Full-window test on Metal](#full-window-test-on-metal) · [Coding with a nearly full window](#coding-with-a-nearly-full-window) · [128K and 256K coding on the M4 Max and Spark](#128k-and-256k-coding-on-the-m4-max-and-spark) · [Repeat the first tool call](#repeat-the-first-tool-call) · [Live example with Wingman Agent](#live-example-with-wingman-agent) · [Why the first tool call takes longer](#why-the-first-tool-call-takes-longer)

### 128K coding agent test on Metal

The [Qwen4 MacBook Air command](#macbook-air-m4-32-gb) allows 131,072 tokens across the input and reply. With INT8 KV the target’s KV and index start at **205 MiB**, reach **385 MiB** for the exchange below and can grow to **1.56 GiB** at full capacity. The [MTP predictor](../../pkg/model/qwen/plan.go) stores four FP32 residual streams per position. On Metal its history starts at 128 MiB, reaches 640 MiB in this exchange and could reach 4 GiB at full capacity. These sizes exclude weights, predictor KV and scratch space.

We captured a local Wingman Agent `wingman exec` request and replayed it through `/v1/responses` with greedy decoding and reasoning off. It contained the agent instructions, session context, five project files and 17 tools. The rendered input was **18,268 tokens**. The tool definitions and calling instructions accounted for 4,963 of those tokens. This measures a partially filled window. The separate [Metal kernel test](../../testdata/attention.m) compares attention at the last position of 128K and 256K windows against the dense reference using synthetic keys and values.

| Turn | Input tokens | Reused | First event of interest | Total | Output tokens |
| --- | ---: | ---: | --- | ---: | ---: |
| Ask for a review of path resolution | 18,268 | 0 | Tool call at 97.66 s | 97.69 s | 26 |
| Return the contents of `paths.go` | 18,966 | 18,293 | First text at 4.17 s | 11.50 s | 179 |
| Repeat the follow-up | 18,966 | 18,966 | First text at 30 ms | 7.45 s | 179 |

This run used 256-token batches, standard 32-value groups and ordinary decoding. The table excludes 7.55 s of startup with an existing weight cache. [Two MTP guesses](../agents.md#coding-agent-measurements) produced the same answer and cut the fully cached retry to 5.34 s.

With 64-value groups and 512-token batches, all six runs produced the same 295-token answer and repeated it on retry. The first tool call ranged from 107.56 to 110.40 seconds with ordinary decoding and from 103.77 to 120.58 seconds with two MTP guesses. On the fully cached retry, the median time for the complete reply was 13.76 seconds with ordinary decoding and 8.74 seconds with MTP.

The server accepts [native Qwen4 function and parameter tags](../../pkg/model/qwen/tools.go) and JSON tool calls. If the model ends its turn immediately after a complete JSON call inside `<tool_call>`, the [decoder](../../server/local/decode.go) can validate it without the closing tag. A token limit, context limit or custom stop sequence cannot close a call this way.

#### Full-window test on Metal

These earlier runs compare the two Macs on the same input. For newer M4 Max results see [reducing work before the first tool call](../benchmarks.md#fixed-input-prefill). Each run fills the window with a single prompt from *I promessi sposi* followed by **128 greedy decode steps**. Qwen4 uses INT4 weights, 64-value groups for routed experts, INT8 KV, 512-token prompt batches and ordinary decoding. Prefill covers the entire input. The [coding agent test](#128k-and-256k-coding-on-the-m4-max-and-spark) reserves space for a tool result and reply.

| Device | Window | Input tokens | Prefill time | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| MacBook Air M4 | 128K | 130,944 | 13m 36s | 160.40 | 20.48 |
| MacBook Pro M4 Max | 128K | 130,944 | 3m 40s | 595.99 | 45.07 |
| MacBook Pro M4 Max | 256K | 262,016 | 7m 38s | 572.29 | 39.46 |

At 128K the M4 Max processed the same prompt at **3.72×** the Air’s rate and decoded at **2.20×** its rate. The table excludes loading. Opening the packed model took 7.41 seconds on the Air. The first M4 Max run spent 46.62 seconds opening the model and packing the 64-value groups.

```sh
# 128K on either Mac
WINGMAN_METAL_BATCH=512 task bench-intervals MODEL=Qwen4-35B-A3B BACKEND=metal \
  BITS=4 EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT=131072 LENGTHS=130944

# 256K on the 128 GB M4 Max
WINGMAN_METAL_BATCH=512 task bench-intervals MODEL=Qwen4-35B-A3B BACKEND=metal \
  BITS=4 EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT=262144 LENGTHS=262016
```

The Air showed one brief macOS memory warning during the 128K run. Neither [coding replay on the Air](#coding-with-a-nearly-full-window) with 64-value groups triggered a warning. If other apps need memory, try `WINGMAN_METAL_BATCH=256`. With standard 32-value groups, INT8 KV and a batch of 256, the Air completed the 65,536-token probe. We stopped the next interval when macOS reported sustained memory pressure. We also stopped a full-window run with INT4 KV and a batch of 128 for the same reason. We have not tested MTP at full capacity on the Air.

### Coding with a nearly full window

We added 37 source files from this checkout to the [17-tool request](../agents.md#coding-agent-measurements). The input grew to **125,975 tokens**. The question asked for a single `read` of `paths.go`, an explanation of model and weight paths, and the INT4 cache layout string from [weight.go](../../internal/checkpoint/weight.go). The string appeared once, about 59K tokens into the input. The file returned by the tool did not contain it. We omitted `prompt_cache_key`, used greedy decoding with reasoning off, and allowed up to 768 tokens per turn.

| Device | Qwen4 INT4 | Read call | First text after file | Both turns | Reply tokens | Retry to first text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Standard, ordinary | 77.09 s | 0.66 s | 111.93 s | 490 | 27 ms |
| DGX Spark | Standard, MTP 2 | 77.47 s | 0.63 s | 108.64 s | 490 | 35 ms |
| DGX Spark | Groups of 64, ordinary | 76.07 s | 0.62 s | 101.12 s | 354 | 40 ms |
| MacBook Air M4 | Groups of 64, ordinary, batch 512 | 798.76 s | 5.11 s | 822.98 s | 382 | 53 ms |
| MacBook Air M4 | Groups of 64, ordinary, batch 256 | 847.32 s | 5.38 s | 869.46 s | 333 | 63 ms |

Each row is one replay, excluding model load. The Spark used FP16 prefill and FP32 KV. The Air used INT8 KV. All runs made the right call, recovered `affine-q4-bf16-ls-v3` and reproduced their own visible answer on retry. All reused 126,000 of 126,673 tokens after the tool result and all 126,673 on retry.

The standard Spark runs and both Air runs gave the full snapshot paths. The Spark run with 64-value groups gave the home directories but omitted the `/models` suffix on two fallbacks. All three runs with larger groups supplied an incorrect line number for the literal. The two batch sizes on the Air also produced different wording and answer lengths. This is one retrieval check. Review the generated references before relying on them.

On the Spark, both standard configurations returned the same 490-token answer. Two MTP guesses helped with that longer answer after a small tool result. The [128-token probes](#filling-a-128k-window) include predictor setup after much larger additions to the prompt. The effect of drafting depends on how much new input and output each turn contains.

#### 128K and 256K coding on the M4 Max and Spark

With the [prefill changes](../architecture/attention.md#reducing-work-before-the-first-tool-call), Qwen4 returned a complete `read` for `paths.go` in **2m 32s at 128K** and **5m 21s at 256K** on the M4 Max. On the Spark with FP32 KV the waits were **52s** and **2m 02s**.

Both builds ran the same Wingman Agent `5daff527` requests through `/v1/responses` with 17 tools, greedy decoding, reasoning off and a 768-token limit per turn. The server started each replay with an empty prompt cache. We supplied the numbered file, waited for the answer and retried the follow-up.

**Read** measures time to the complete tool arguments on `9c329ef`. **Prior read** uses `0748d89` at the same precision. **Text** starts when the client submits the file and ends at the first visible text. **Both** includes both complete responses. **Retry** measures time to visible text on the identical follow-up. Times exclude startup and reading the file. See [model startup](#model-startup) for the separate loader comparison.

| Device and KV | Input tokens | Prior read | Read | Less time | Text | Both | Reply tokens | Retry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max INT8 | 125,975 | 167.09 s | 152.20 s | 8.9% | 0.72 s | 159.59 s | 312 | 21 ms |
| M4 Max INT8 | 257,047 | 354.35 s | 321.06 s | 9.4% | 0.79 s | 328.94 s | 287 | 36 ms |
| Spark FP32 | 125,975 | 61.65 s | 52.46 s | 14.9% | 0.56 s | 59.15 s | 277 | 43 ms |
| Spark FP32 | 257,047 | 149.31 s | 121.87 s | 18.4% | 0.77 s | 130.21 s | 320 | 48 ms |
| Spark INT8 | 125,975 | 76.66 s | 64.09 s | 16.4% | 0.59 s | 70.89 s | 280 | 40 ms |
| Spark INT8 | 257,047 | 166.46 s | 135.71 s | 18.5% | 0.78 s | 144.38 s | 350 | 68 ms |

Times are medians of three fresh replays per build, varying which build ran first. Mac timings varied with sustained load. At 128K the earlier build took 159.7–167.2 s and the updated build took 151.4–162.1 s. The updated build was slower in one of those three pairs. The [paired batch comparison](#alternating-builds) alternates shorter sections to limit this effect.

In a separate trial we started one fresh process per long prompt and timed from launch through the complete call. These single runs varied independently of the medians above. With warm files, the updated engine took 151.88 s at 128K and 305.97 s at 256K on the M4 Max. The Spark took 54.75 s and 125.13 s with FP32 KV, or 66.67 s and 138.36 s with INT8 KV.

These long runs used Qwen4 INT4 with 64-value expert groups and no MTP. Batches had up to 512 tokens on Metal and 2,048 on CUDA. We enabled `WINGMAN_CUDA_FP16=1` on the Spark. The FP32 KV rows use FP16 inputs for eligible projections. The [M4 Air](#coding-with-a-nearly-full-window) took **13m 19s** with the same token count and Metal settings on an earlier capture with different files. Use the [fixed-text comparison](#full-window-test-on-metal) for identical input.

The prompts included 42 and 110 files from `8a52127`. The INT4 layout appeared once near tokens 58,541 and 123,797 respectively. Every answer recovered `affine-q4-bf16-ls-v3` and described the path overrides and defaults. Within each row, replies matched the earlier build and the retry byte for byte. The server reused 126,000 of 126,627 input tokens at 128K and 257,072 of 257,699 at 256K. Only 627 new input tokens needed processing.

#### Repeat the first tool call

Install Qwen4 and Wingman Agent, then run these from an engine checkout containing commit `8a52127`. The [benchmark](../../scripts/bench-agent) starts its own server on loopback and prints one JSON result. `SIZE=small` uses three source files. The larger sizes use the [same ordered files and question](../../scripts/bench-agent/sources.json) as the table above.

```sh
task bench-agent BACKEND=metal KV_BITS=8 SIZE=small
task bench-agent BACKEND=metal KV_BITS=8 SIZE=128k
task bench-agent BACKEND=metal KV_BITS=8 SIZE=256k
task bench-agent BACKEND=cuda KV_BITS=32 SIZE=128k
task bench-agent BACKEND=cuda KV_BITS=32 SIZE=256k
```

The benchmark captures the installed `wingman exec` request in an empty temporary workspace. It runs Qwen4 INT4 with 64-value expert groups and no MTP. It sets the Metal batch limit to 512 or the CUDA limit to 2,048 with `WINGMAN_CUDA_FP16=1`. The only tool result it supplies is the pinned, numbered `paths.go`. It checks the call, both path settings, the layout string and a byte-identical reply on a fully cached retry. Add `-- -read-only` to test the [single-tool case](#why-the-first-tool-call-takes-longer) separately.

`read_seconds` starts at request submission. `launch_to_read_s` includes starting the server and opening the model. Both end when the complete call arrives. `first_text_after_file_s` starts when the client submits the file. Compare `request_sha256`, `input_tokens`, `tools` and `answer_sha256` across builds at the same settings.

Agent versions and session context can change the input. For a controlled comparison, prepare a request once and pass it to each server build. Preparing the request needs no GPU. Keep the JSON private as it contains source code and agent instructions.

```sh
request=$(mktemp)
go run ./scripts/bench-agent -prepare -size 128k > "$request"
go run ./scripts/bench-agent -size 128k -template "$request" -server bin/wingman-server
```

Use `-template -` to read a prepared request from stdin on a machine without the Git history or the agent. That machine needs the matching `paths.go`, server binary and weights. Without Task, the Go command defaults to INT8 KV on Metal and FP32 KV on CUDA.

#### Live example with Wingman Agent

Start the [M4 Max server](#macbook-pro-m4-max-128-gb) with the desired context. From the project root in another terminal, pipe source files into Wingman Agent. This leaves `paths.go` out so the agent has to request it. This example chooses a different file list from the benchmark. With Wingman Agent `5daff527` and 17 tools, the two examples produced about 126K and 257K input tokens. Local instructions and tools can change the count.

```sh
files=67  # 128K server. Set files=112 for the 256K server.
{
  git ls-tree -r --name-only 8a52127 |
    grep -E '\.(go|m|h|cc|cu|cuh|metal)$' | grep -Ev '^paths(_test)?\.go$' |
    head -n "$files" | while IFS= read -r file; do
      printf '\n--- %s ---\n' "$file"
      git show "8a52127:$file"
    done
  printf '\n%s\n' 'Use read exactly once on paths.go. Explain snapshot and packed weight paths, including overrides and defaults. Quote the exact INT4 cache layout string from internal/checkpoint/weight.go above. Do not run commands or edit files.'
} | env -u WINGMAN_URL OPENAI_BASE_URL=http://127.0.0.1:8081/v1 OPENAI_API_KEY=local \
  wingman exec --model qwen4-35b-a3b --effort none --ephemeral -
```

### Why the first tool call takes longer

The first Qwen4 request has to build attention and recurrent history for every uncached input token across 40 layers. The server then waits for the complete tool arguments before releasing the call. In the [earlier 128K replay](#coding-with-a-nearly-full-window), returning the file reused the whole prompt and 25 of the 26 generated tokens. Only 673 new input tokens needed processing. The [M4 Max replays](#128k-and-256k-coding-on-the-m4-max-and-spark) needed 627. Repeating the follow-up skipped prefill entirely.

How much do the tool definitions cost? Following [Basalt's work on deferred tools](https://github.com/jesdga95/basalt/commit/38e3d7f8e1611fccdbdcec981a59d8b7f08f8892), we replayed the same messages with only the `read` schema. Removing the other 16 schemas saved 4,690 tokens. That is 24.7% of the 18,984-token request, 3.7% at 125,975 tokens and 1.8% at 257,047 tokens.

In a separate test of the updated engine we started six fresh servers per device, alternating which tool set ran first in each pair. Each cell gives the median of three runs to the complete call. **Ready** starts at request submission. **From launch** includes the time to start the process and load the model with warm files. Input preparation is excluded.

| Qwen4 without MTP | Tools | Input tokens | Ready | From launch |
| --- | ---: | ---: | ---: | ---: |
| M4 Max, INT8 KV | 17 | 18,984 | 23.15 s | 24.54 s |
| M4 Max, INT8 KV | 1 | 14,294 | 18.12 s | 19.36 s |
| Spark, FP32 KV | 17 | 18,984 | 7.83 s | 10.38 s |
| Spark, FP32 KV | 1 | 14,294 | 6.00 s | 8.47 s |

All runs requested the right file and retrieved the layout string. The final wording changed with the tool set. Restricting the tools also limits what the agent can do. The engine leaves that choice to the client. The build comparisons above kept all 17 tools.

On the Spark we profiled 18 batches of 2,048 tokens per KV setting on the [257,047-token coding prompt](#128k-and-256k-coding-on-the-m4-max-and-spark) at `9c329ef`. Each row averages the GPU time shares for five batches. The early batches started between 8,192 and 65,536 tokens and the late ones between 196,608 and 253,952.

| Spark KV | Prompt | Projections | Experts | Attention | Recurrence | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | Early | 26.4% | 34.2% | 10.7% | 16.3% | 12.4% |
| FP32 | Late | 19.2% | 25.2% | 35.1% | 11.6% | 9.0% |
| INT8 | Early | 34.0% | 27.8% | 15.1% | 13.1% | 10.0% |
| INT8 | Late | 30.3% | 24.9% | 24.2% | 11.6% | 9.0% |

Attention includes the index, block selection, softmax and the weighted sum. Fused kernels count under their first operation. With FP32 KV, eligible projections use FP16 inputs. The longer the prompt, the more time the index spends scoring candidate blocks.

On the M4 Max we sampled two 512-token batches in a single 256K run with matrix scoring, 4-bit weights, expert groups of 64 and INT8 KV. The table shows shares of sampled GPU time before the later changes to projection and expert tiles.

| Batch starts at | Dense projections | Routed experts | Attention scores, softmax and values | Index scoring and selection |
| ---: | ---: | ---: | ---: | ---: |
| 15,872 | 44.9% | 27.7% | 12.3% | 0.9% |
| 261,120 | 37.4% | 22.9% | 11.5% | 10.8% |

Sparse attention limits the number of keys used in each weighted sum. The index still scores a growing history of candidate blocks. Projections and experts run for every new token and together account for over 60% of GPU time even near 256K.

We also tried the [image projection path](../../internal/gpu/metal_darwin.m) for Qwen4 text on the M4 Max. A prototype cached 342 unpacked FP16 matrices at a cost of 2.99 GiB. After warmup it reached 947 versus 822 tokens/s at 8,192 tokens (four runs per mode, median). At 130,944 tokens the text kernel at the time took 193.84 seconds and the prototype took 198.34 seconds in one paired run. CPU tests ran during part of the first pass. The prototype agreed on 118 of 128 next-token choices for the same continuation. We kept the existing text kernel.

Qwen4 selects eight routed experts per token plus a shared expert. In a separate Metal profile with an earlier tool format, each batch touched **197 of 256 experts per layer** on average. We measured 35 full batches of 512 tokens across 40 layers. In ten sampled batches, Metal spent 30.3% of measured GPU time on routed expert computation, 37.3% on other projections including shared experts, 14.9% on attention and 0.6% on choosing experts. These percentages describe the measured GPU work, excluding server and scheduling time.

[ds4](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L62846-L62930) switches between small row operations and grouped matrix multiplication. [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py) groups token assignments by expert and aligns the groups to tiles. [oMLX](https://github.com/jundot/omlx/blob/ac72c2f80a8d4d4888c8d7765382e117b39c8361/omlx/patches/moe_routes.py) uses indices to read original token rows. Wingman’s [Metal kernels](../../internal/kernels/experts/route.metal) already group assignments and share the input to the gate and up projections. For subsequent agent turns, [prefix reuse](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) skips this work for matching input.

## Decoder architecture

The [Go program](../../pkg/model/qwen/plan.go) describes the 40-layer text decoder with four residual streams, lexical embeddings, gated delta recurrence, indexed attention and eight routed experts plus a shared expert. The [Metal host](../../internal/gpu/metal_darwin.m) and [CUDA host](../../internal/gpu/cuda.cu) use the same [projection kernels](../../internal/kernels/projection/dense.inc) and [portable kernels](../../internal/kernels/portable.h). The Metal host compiles the embedded source once per engine.

See [sparse attention](../architecture/attention.md#sparse-attention-on-both-gpus) for the selection algorithm and [prompt formats](../architecture/generation.md#prompt-formats) for tool rendering.

## Related guides

[Images and video](../architecture/vision.md) · [Weights and packing](../architecture/weights.md) · [KV cache](../architecture/kv-cache.md) · [Coding agents](../agents.md) · [Cross-model comparisons](../benchmarks.md)
