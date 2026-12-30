# Mistral 5 Nano Preview

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

The NemoChonk Nano preview uses MXFP4 experts. Keep the dense weights in BF16 or pack them locally to INT8. See [weight precision](#mistral-5-weight-precision-on-the-dgx-spark) for the measurements.

[Device settings](#device-settings) · [Sampling and reasoning](#sampling-and-reasoning) · [Multi-token prediction](#multi-token-prediction) · [Benchmarks](#benchmarks) · [Related guides](#related-guides)

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Original MXFP4 experts with BF16 or locally packed INT8 dense weights | 63.33 GB | MacBook Pro M4 Max and DGX Spark |

## Device settings

### MacBook Air M4 (32 GB)

The language weights require at least 53.62 GB. The M4 runs the small Metal test fixture. Use the Spark for the full model. With a local snapshot, `task inspect REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview` reads just the headers.

### MacBook Pro M4 Max (128 GB)

The full snapshot fits on the 128 GB M4 Max. To reproduce the [tool-call check](#tool-call-check), use the original MXFP4 and BF16 weights, FP32 KV and a 4,096-token context. Each trial started with an empty prompt cache.

```sh
task server REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview NAME=mistral \
  BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=4096 LISTEN=127.0.0.1:8081
```

### DGX Spark

For these CUDA examples, first [configure the Spark](../setup.md#spark-environment).

Use `BITS=8` for chat on this Spark. On first open the engine packs the large dense matrices, embedding and output head into INT8 and caches them locally. This keeps the original MXFP4 experts, router and small projections. The resulting text weights occupy 53.62 GB. Allow about 5.6 GB of extra disk space. Use `BITS=4` or `BITS=0` for the original 57.92 GB mix of BF16 and MXFP4. See the [precision results](#mistral-5-weight-precision-on-the-dgx-spark).

The first 2,048 tokens use ordinary causal attention. Beyond that, the learned indexer chooses 2,048 keys per token across the full history. The target and the MTP predictor use separate indexer caches. This follows [ds4’s Mistral 5 reference](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L73679-L73757) with FP32 index keys. `-context` reserves memory up front. The checkpoint’s advertised context length is larger than the contexts benchmarked here.

```sh
WINGMAN_CUDA_FP16=1 task server REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview NAME=mistral \
  BACKEND=cuda BITS=8 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -mtp -draft-tokens 1
```

One MTP guess finished the [two-turn coding exchange](../agents.md#coding-agent-measurements) in 23.71 seconds. Ordinary decoding took 27.31 seconds. Both returned the same 248-token reply.

## Sampling and reasoning

Greedy decoding is the default. With `-model-sampling`, Mistral 5 uses the preset below. See [sampling and reasoning effort](../architecture/generation.md#sampling-and-reasoning-effort) for overrides.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 1 | 1 | Off | 0.005 | 0 |

Use `-reasoning-effort` in the CLI or `Request.ReasoningEffort` in Go. The values below are the settings sent to the model.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Mistral 5 Nano | low | low | low | high | high | max |

The Tekken template sends the requested effort in `[MODEL_SETTINGS]`. At any effort, the model can answer directly, call a tool or begin a private `[THINK]` block. Even at low effort, the model can generate many private tokens before a visible response. Use `wingman --model mistral --effort high` in the agent or `-thinking` with the standalone CLI for high effort.

### Tool-call check

The previous template appended `[THINK]`. The model now decides when to start private reasoning. On 30 December 2026 we ran the same tool requests with both templates. The table gives median time to a validated `read_file` call, **before → after**. We used the original MXFP4 and BF16 weights, greedy decoding, an empty prompt cache and a 4,096-token context. Each effort had two file paths and three trials per path.

| GPU | Low effort, s | High effort, s | Valid calls per build | Visible bytes |
| --- | ---: | ---: | ---: | ---: |
| M4 Max | 2.30 → 2.16 | 6.05 → 5.66 | 12 / 12 | 0 |
| M4 Max repeat | 1.96 → 2.05 | 5.37 → 6.31 | 12 / 12 | 0 |
| GB10 | 1.76 → 1.81 | 5.17 → 5.23 | 12 / 12 | 0 |

Each request produced exactly one call with the requested path. The model still chose `[THINK]` in every trial with the new template. The total prompt and output token count stayed the same for each pair. The M4 Max timing difference changed direction on the repeat. These runs show no consistent latency gain.

## Multi-token prediction

Add `-mtp` for one guess per step. The predictor ships with the checkpoint. See [how MTP verifies a guess](../architecture/generation.md#qwen4-and-mistral-5-mtp).

```sh
task run MODEL=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview BITS=8 CONTEXT=8192 -- -mtp -max-tokens 1024
```

## Benchmarks

[Prefill and decode](#prefill-and-decode) · [CUDA activation precision](#cuda-activation-precision) · [Speculative decoding measurements](#speculative-decoding-measurements) · [Longer contexts](#longer-contexts) · [Filling a 128K window](#filling-a-128k-window) · [Model startup](#model-startup) · [Tool results with prompt reuse](#tool-results-with-prompt-reuse) · [Coding with 17 tools](#coding-with-17-tools) · [Fixed input prefill](#fixed-input-prefill) · [Mistral 5 weight precision on the DGX Spark](#mistral-5-weight-precision-on-the-dgx-spark) · [Sparse attention on Metal](#sparse-attention-on-metal)

### Prefill and decode

Rates are tokens/s on the [warm prompt benchmark](../benchmarks.md#current-prefill-and-decode-throughput) with FP32 KV, a 4,096-token context and eight teacher-forced decode steps per trial.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Mistral 5 Nano MXFP4 | 547.25 | 1,139.41 | 1,365.11 | 18.69 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | 499.89 | 967.49 | 1,197.49 | 26.31 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, FP16 prefill | 572.88 | 1,219.44 | 1,638.30 | 26.28 |

```sh
# DGX Spark, with the environment from docs/setup.md
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-prefill MODEL="$model"
task bench-prefill MODEL="$model" BITS=8
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL="$model" BITS=8
```

### Mistral 5 weight precision on the DGX Spark

`BITS=8` keeps the routed experts in MXFP4. For longer inputs, add `WINGMAN_CUDA_FP16=1` to use FP16 operands for wide INT8 projections and fused attention during prefill, with FP32 accumulation. The [throughput table](#prefill-and-decode) reports both modes.

On the same 256-token passage as the [Qwen4 weight comparison](qwen-4.md#qwen4-weight-precision-on-the-dgx-spark), INT8 matched the original checkpoint's top choice 245 times with mean KL of 0.0033 nats. With FP16 prefill it matched 247 times with mean KL of 0.0034 nats.

```sh
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
WINGMAN_CUDA_FP16=1 task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
```

### CUDA activation precision

[Accuracy check on the Spark](../benchmarks.md#cuda-activation-precision) after a 2,048-token prompt. Top-1 counts matches over 64 predictions. KL divergence and next-token losses are in nats.

| Checkpoint | CUDA mode | Top-1 | Mean KL | Default loss | Selected loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Mistral 5 Nano INT8 / MXFP4 | FP16 prefill | 63/64 | 0.000640 | 2.854436 | 2.855429 |

```sh
task bench-activations MODEL=NemoChonk-Nano-95B-A7B-Preview BITS=8
```

### Speculative decoding measurements

[Greedy chat](../benchmarks.md#speculative-decoding-measurements) with 96 output tokens per prompt, including prefill. Each rate is the median of three trials. Multipliers compare assisted and ordinary decoding on the same build. Fractions show accepted proposals out of all proposals checked.

| Device | Checkpoint | Method | B-tree tokens/s | Accepted | Go tokens/s | Accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Mistral 5 Nano MXFP4 | MTP | 21.49 (1.18×) | 33/61 | 21.24 (1.18×) | 32/62 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | MTP | 28.21 (1.12×) | 33/61 | 27.86 (1.12×) | 32/62 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, FP16 prefill | MTP | 28.33 (1.12×) | 33/61 | 27.88 (1.12×) | 32/62 |

```sh
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" BITS=8
WINGMAN_CUDA_FP16=1 task bench-spec MODEL="$model" BITS=8
```

### Longer contexts

Each cell shows **prefill / decode tokens per second** for a fresh prompt and 96 greedy decode steps. See the [long-context protocol](../benchmarks.md#longer-contexts).

The [sparse indexer](../../internal/kernels/attention/selector.cuh) retains all causal keys in memory and selects 2,048 per query. On Spark, the optimized implementation matched the reference selector’s top token on 32 teacher-forced predictions at prompt lengths from 2,045 to 8,192. The two computations use different reduction orders, so their logits can differ slightly.

| Device and mode | 128 | 512 | 2,048 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark, MXFP4 | 541.96 / 18.79 | 1,128.75 / 18.73 | 1,362.41 / 18.48 | 1,246.73 / 18.38 | 1,199.85 / 18.30 |
| DGX Spark, MXFP4, MTP | 545.27 / 19.81 | 1,134.27 / 19.67 | 1,356.59 / 19.15 | 1,246.40 / 18.43 | 1,200.12 / 20.79 |
| DGX Spark, INT8 / MXFP4, FP16 prefill | 575.67 / 26.78 | 1,217.69 / 26.65 | 1,624.15 / 26.11 | 1,538.82 / 25.45 | 1,447.88 / 25.83 |
| DGX Spark, INT8 / MXFP4, FP16 prefill, MTP | 576.81 / 26.19 | 1,216.77 / 24.29 | 1,628.22 / 25.45 | 1,543.65 / 25.32 | 1,475.79 / 26.79 |

For a chat-style summary, both modes generated the same 96 tokens, including any private reasoning, from a 4,414-token prompt. These are median end-to-end rates from two trials per mode with an 8,192-token context, including prefill.

| Mistral 5 Nano on DGX Spark | Ordinary tokens/s | MTP tokens/s | Accepted |
| --- | ---: | ---: | ---: |
| BF16 / MXFP4 | 10.95 | 12.56 | 38/56 |
| INT8 / MXFP4, FP16 prefill | 14.48 | 15.96 | 37/57 |

```sh
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-ds4 MODEL="$model"
task bench-ds4 MODEL="$model" MTP=1
WINGMAN_CUDA_FP16=1 task bench-ds4 MODEL="$model" BITS=8
WINGMAN_CUDA_FP16=1 task bench-ds4 MODEL="$model" BITS=8 MTP=1

export WM_SPEC_PROMPT="$(printf 'Read the excerpt and summarize it in English in three paragraphs.\n\n'
  head -c 16110 .cache/promessi_sposi.txt
  printf '\n\nPlease summarize the excerpt now.')"
task bench-spec MODEL="$model" CONTEXT=8192 RUNS=2
WINGMAN_CUDA_FP16=1 task bench-spec MODEL="$model" BITS=8 CONTEXT=8192 RUNS=2
unset WM_SPEC_PROMPT
```

### Filling a 128K window

Each cell gives **appended input / decode tokens per second** in one [incremental run](../benchmarks.md#filling-a-128k-window) with FP32 KV, INT8 dense weights, MXFP4 experts and FP16 prefill. The final 128-token reply fills the window.

| DGX Spark model and decoding | 16,384 | 32,768 | 65,536 | 130,944 |
| --- | ---: | ---: | ---: | ---: |
| Mistral 5 Nano INT8 / MXFP4, ordinary | 1,477.22 / 25.09 | 1,270.31 / 24.52 | 1,030.57 / 23.81 | 747.19 / 22.55 |
| Mistral 5 Nano INT8 / MXFP4, MTP 1 | 1,473.65 / 25.80 | 1,269.72 / 23.59 | 1,030.74 / 23.10 | 742.58 / 18.53 |

For ordinary decoding, omit `MTP` and `DRAFT_TOKENS`.

```sh
lengths=16384,32768,65536,130944
WINGMAN_CUDA_FP16=1 task bench-intervals MODEL=NemoChonk-Nano-95B-A7B-Preview BACKEND=cuda \
  BITS=8 LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=1
```

### Fixed input prefill

[Single prompts with 128 greedy decode steps](../benchmarks.md#fixed-input-prefill), in tokens/s. Prior rates used `0748d89` and updated rates used `9c329ef`. Within each pair the first and last logits and all 128 token IDs matched exactly.

| Device, model and KV | Input tokens | Prior prefill | Prefill | Gain | Prior decode | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spark Mistral 5 Nano, FP32 / FP16 prefill | 130,944 | 1,338.58 | 1,463.88 | +9.4% | 22.73 | 22.93 |

### Model startup

Median [time to open the model](../benchmarks.md#model-startup) in three fresh processes per loader with cached weights, a 131,072-token context and FP32 KV.

| Device | Model | Prior open | Open | Less time |
| --- | --- | ---: | ---: | ---: |
| M4 Max | Mistral 5 Nano | 13.56 s | 6.12 s | 54.9% |
| Spark | Mistral 5 Nano | 25.57 s | 12.56 s | 50.9% |

### Sparse attention on Metal

Mistral on Metal also benefited from reusing each selected key and value across eight query heads. At 16,384 prompt tokens and 32 greedy steps, prefill went from 226 to 327 tokens/s and decode from 24.02 to 28.61. The same output checks passed.

### Tool results with prompt reuse

[Time to first visible text](../benchmarks.md#prompt-reuse-measurements) after a tool result, including prefill and any private reasoning.

| Device | Checkpoint | Method | Reused / input tokens | Cached | Empty cache |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | MTP | 146 / 199 | 893.93 ms | 932.74 ms |

### Coding with 17 tools

Median seconds across three [coding replays](../agents.md#coding-agent-comparison) per build with a 131,072-token context and an empty cache. The client requested `paths.go`, then returned the file. The **Prior tool** column uses `0748d89`. The other timings use `9c329ef`. **Text** measures time to the first visible text after submitting the file. **Both** covers the two complete turns.

| Machine | Model and predictor | Input tokens | Prior tool | Tool | Text | Both | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max | Mistral 5 Nano, MTP 1 | 18,444 | 54.47 s | 48.86 s | 5.34 s | 58.56 s | 301 |
| Spark | Mistral 5 Nano, MTP 1 | 18,444 | 15.89 s | 15.55 s | 4.64 s | 24.71 s | 302 |

#### Five project files

An [earlier request](../agents.md#coding-agent-measurements) included five files and allowed up to 1,536 output tokens per turn. This is a single run.

| Device | Model and decoding | First input | Time to read call | First text after file | Both turns | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, MTP 1 | 17,833 | 15.64 s | 3.90 s | 23.71 s | 248 |

## Related guides

[Images and video](../architecture/vision.md) · [Weights and packing](../architecture/weights.md) · [KV cache](../architecture/kv-cache.md) · [Coding agents](../agents.md) · [Cross-model comparisons](../benchmarks.md)
