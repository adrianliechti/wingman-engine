# Inkling-2-Mini

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

The Mini checkpoint includes its DSpark predictor. The decoder uses both NVFP4 and MXFP8 routed experts.

[Device settings](#device-settings) · [Sampling and reasoning](#sampling-and-reasoning) · [Inkling DSpark](#inkling-dspark) · [Benchmarks](#benchmarks) · [Related guides](#related-guides)

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Original NVFP4 and MXFP8 experts, BF16 dense weights | 20.19 GB including DSpark | DGX Spark |

## Device settings

### DGX Spark

For these CUDA examples, first [configure the Spark](../setup.md#spark-environment).

Use `BITS=4` with the pinned [Inkling files](../../pkg/download/manifests/inkling-files.txt). The text decoder uses 18.89 GB of weights. It keeps the trained NVFP4 experts in the first 20 layers and MXFP8 experts in the last four. Three passes through the 12 middle layers share weights. Each of the 48 layer visits has its own KV cache and convolution state. At 4,096 tokens, FP32 KV uses 1,216 MiB with the predictor off.

```sh
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task server REPO=thinkingmachines/Inkling-2-Mini NAME=inkling \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -mtp -draft-tokens 1
```

One DSpark guess reduced the [coding exchange](../agents.md#coding-agent-measurements) from 48.75 to 41.06 seconds with the same reply. FP16 enables fused attention. The [native kernels](../../internal/kernels/experts/inkling_fp4.cuh) use NVFP4 or MXFP8 expert inputs to match each layer on chunks of at least 512 tokens. Shorter chunks, verification and decoding keep higher-precision expert inputs. Both switches use the same weights. See the [speed](#prefill-and-decode) and [precision](#cuda-activation-precision) measurements.

Wingman explicitly selects effort `0` for interactive use. In the agent, `--effort high` selects the [upstream template’s default](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/chat_template.jinja) of `0.9`. Both settings can produce private reasoning before the first visible text. The output budget includes those tokens. The one-word test took 50 output tokens on the Spark.

### MacBook Air M4 (32 GB)

`task test-gpu BACKEND=metal` checks a small model with the same three passes, both expert encodings, the sliding cache and DSpark. Full checkpoint measurements here are from the Spark.

## Sampling and reasoning

Greedy decoding is the default. With `-model-sampling`, Inkling uses the preset below. See [sampling and reasoning effort](../architecture/generation.md#sampling-and-reasoning-effort) for overrides.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Inkling-2-Mini](https://unsloth.ai/docs/models/inkling-2-mini) | 1 | 1 | Off | 0 | 0 |

Use `-reasoning-effort` in the CLI or `Request.ReasoningEffort` in Go. The values below are the settings sent to the model.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 |

## Inkling DSpark

`-mtp` loads `mtp.safetensors` alongside the target. The [DSpark predictor](https://github.com/vllm-project/vllm/blob/27f0e3bbcb0464a597c5ffed5de6d0d7b803a04d/vllm/models/inkling2/nvidia/dspark.py) mixes features from four target depths, predicts a masked block and conditions each guess on the previous token. Use `-draft-tokens` from 1 to 7. CUDA defaults to one guess, which gave the best throughput on the two Spark prompts. Metal defaults to three. The target verifies the guesses and restores the convolution history at the accepted boundary.

```sh
model=/data/wingman/models/Inkling-2-Mini
task run MODEL="$model" BACKEND=cuda -- -mtp -draft-tokens 1 -max-tokens 1024
task bench-spec MODEL="$model" BACKEND=cuda DRAFT_TOKENS=1
WINGMAN_CUDA_FP16=1 task bench-spec MODEL="$model" BACKEND=cuda DRAFT_TOKENS=1
```

## Benchmarks

[Prefill and decode](#prefill-and-decode) · [CUDA activation precision](#cuda-activation-precision) · [Speculative decoding measurements](#speculative-decoding-measurements) · [Longer contexts](#longer-contexts) · [Filling a 128K window](#filling-a-128k-window) · [Model startup](#model-startup) · [Tool results with prompt reuse](#tool-results-with-prompt-reuse) · [Coding with 17 tools](#coding-with-17-tools) · [Incremental prefill](#incremental-prefill) · [KV precision](#kv-precision)

### Prefill and decode

Rates are tokens/s on the [warm prompt benchmark](../benchmarks.md#current-prefill-and-decode-throughput) with FP32 KV, a 4,096-token context and eight teacher-forced decode steps per trial.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Inkling-2-Mini | 558.86 | 1,300.52 | 1,466.00 | 27.26 |
| DGX Spark | Inkling-2-Mini, FP16 prefill | 568.32 | 1,348.52 | 1,722.58 | 27.14 |
| DGX Spark | Inkling-2-Mini, NVFP4 / MXFP8 inputs | 557.84 | 1,341.10 | 1,636.18 | 27.39 |
| DGX Spark | Inkling-2-Mini, FP16 + NVFP4 / MXFP8 | 564.91 | 1,398.82 | 1,961.58 | 27.32 |

```sh
# DGX Spark, with the environment from docs/setup.md
task bench-prefill MODEL=/data/wingman/models/Inkling-2-Mini
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=Inkling-2-Mini
```

### CUDA activation precision

[Accuracy check on the Spark](../benchmarks.md#cuda-activation-precision) after a 2,048-token prompt. Top-1 counts matches over 64 predictions. KL divergence and next-token losses are in nats.

| Checkpoint | CUDA mode | Top-1 | Mean KL | Default loss | Selected loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | FP16 prefill | 62/64 | 0.000701 | 2.645661 | 2.653643 |
| Inkling-2-Mini | NVFP4 / MXFP8 | 62/64 | 0.003685 | 2.645661 | 2.657615 |
| Inkling-2-Mini | FP16 + NVFP4 / MXFP8 | 60/64 | 0.003052 | 2.645661 | 2.632119 |

```sh
task bench-activations MODEL=Inkling-2-Mini
```

### Speculative decoding measurements

[Greedy chat](../benchmarks.md#speculative-decoding-measurements) with 96 output tokens per prompt, including prefill. Each rate is the median of three trials. Multipliers compare assisted and ordinary decoding on the same build. Fractions show accepted proposals out of all proposals checked.

| Device | Checkpoint | Method | B-tree tokens/s | Accepted | Go tokens/s | Accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Inkling-2-Mini | DSpark, 1 guess | 30.33 (1.10×) | 35/59 | 31.07 (1.14×) | 37/57 |
| DGX Spark | Inkling-2-Mini, FP16 prefill | DSpark, 1 guess | 30.34 (1.10×) | 35/59 | 31.17 (1.14×) | 38/57 |

The Inkling chat prompts used 36 and 41 tokens, below the 512-token threshold for packing expert inputs. The [longer prompts](#longer-contexts) show how the result changes with context length.

### Longer contexts

Each cell shows **prefill / decode tokens per second** for a fresh prompt and 96 greedy decode steps. See the [long-context protocol](../benchmarks.md#longer-contexts).

For long prompts on the Spark, enabling both FP16 attention and packed expert inputs gave the highest prefill throughput. With the default CUDA math, DSpark helped at 512 and 8,192 tokens on this text. For longer prompts with short replies, start with ordinary decoding. DSpark works well on the [short chat prompts](#speculative-decoding-measurements).

| DGX Spark | 128 | 512 | 2,048 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 553.34 / 28.85 | 1,293.28 / 27.28 | 1,466.24 / 25.20 | 1,166.76 / 22.51 | 884.65 / 19.35 |
| DSpark, 1 guess | 550.00 / 25.15 | 1,276.10 / 27.50 | 1,465.30 / 21.11 | 1,162.16 / 22.77 | 881.91 / 17.43 |
| FP16 prefill | 564.00 / 29.03 | 1,348.61 / 27.42 | 1,729.54 / 25.25 | 1,644.52 / 22.58 | 1,557.79 / 19.36 |
| FP16 + NVFP4 / MXFP8 | 566.82 / 28.84 | 1,396.85 / 27.30 | 1,959.06 / 25.22 | 1,852.34 / 22.51 | 1,746.41 / 19.34 |
| FP16 + NVFP4 / MXFP8, DSpark | 560.97 / 26.13 | 1,399.47 / 27.68 | 1,951.89 / 19.61 | 1,850.81 / 21.91 | 1,745.16 / 17.46 |

```sh
task bench-ds4 MODEL=Inkling-2-Mini
task bench-ds4 MODEL=Inkling-2-Mini MTP=1
WINGMAN_CUDA_FP16=1 task bench-ds4 MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-ds4 MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-ds4 MODEL=Inkling-2-Mini MTP=1
task bench-intervals MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 task bench-intervals MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-intervals MODEL=Inkling-2-Mini
```

### Filling a 128K window

Each cell gives **appended input / decode tokens per second** in one [incremental run](../benchmarks.md#filling-a-128k-window) with FP32 KV, FP16 prefill with packed NVFP4 and MXFP8 expert inputs. The final 128-token reply fills the window.

| DGX Spark model and decoding | 16,384 | 32,768 | 65,536 | 130,944 |
| --- | ---: | ---: | ---: | ---: |
| Inkling-2-Mini, ordinary | 1,756.00 / 19.58 | 1,426.10 / 15.13 | 1,020.50 / 9.66 | 683.05 / 5.74 |
| Inkling-2-Mini, DSpark 1 | 1,744.30 / 17.42 | 1,407.81 / 12.71 | 1,014.36 / 7.90 | 681.00 / 4.43 |

For ordinary decoding, omit `MTP` and `DRAFT_TOKENS`.

```sh
lengths=16384,32768,65536,130944
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-intervals MODEL=Inkling-2-Mini BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=1
```

### Model startup

Median [time to open the model](../benchmarks.md#model-startup) in three fresh processes per loader with cached weights, a 131,072-token context and FP32 KV.

| Device | Model | Prior open | Open | Less time |
| --- | --- | ---: | ---: | ---: |
| Spark | Inkling-2-Mini | 4.81 s | 3.98 s | 17.2% |

### Incremental prefill

Each cell shows **appended input / decode tokens per second** for the last 2,048 input tokens at each context length. See [incremental prefill](../benchmarks.md#incremental-prefill) for the protocol.

| Device and model | 2,048 | 4,096 | 6,144 | 8,192 |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark, Inkling-2-Mini | 1,450.41 / 25.31 | 1,255.85 / 24.29 | 1,064.69 / 23.36 | 995.23 / 22.58 |
| DGX Spark, Inkling-2-Mini, FP16 prefill | 1,708.39 / 25.24 | 1,654.61 / 24.23 | 1,614.09 / 23.31 | 1,576.01 / 22.52 |
| DGX Spark, Inkling-2-Mini, FP16 + NVFP4 / MXFP8 | 1,930.23 / 25.33 | 1,858.48 / 24.34 | 1,821.10 / 23.44 | 1,770.36 / 22.62 |

### KV precision

On the Spark, `task bench-kv MODEL=Inkling-2-Mini PREFILL=2048 DECODE=64` gave 60/64 top-token matches and 0.00152 mean KL for INT8. INT4 gave 59/64 matches and 0.01624 mean KL. These short comparisons measure agreement on one passage.

### Tool results with prompt reuse

[Time to first visible text](../benchmarks.md#prompt-reuse-measurements) after a tool result, including prefill and any private reasoning.

| Device | Checkpoint | Method | Reused / input tokens | Cached | Empty cache |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | Inkling-2-Mini | DSpark | 157 / 242 | 1,495.66 ms | 1,579.50 ms |
| DGX Spark | Inkling-2-Mini, FP16 prefill | DSpark | 157 / 242 | 1,499.63 ms | 1,576.89 ms |

### Coding with 17 tools

Median seconds across three [coding replays](../agents.md#coding-agent-comparison) per build with a 131,072-token context and an empty cache. The client requested `paths.go`, then returned the file. The **Prior tool** column uses `0748d89`. The other timings use `9c329ef`. **Text** measures time to the first visible text after submitting the file. **Both** covers the two complete turns.

| Machine | Model and predictor | Input tokens | Prior tool | Tool | Text | Both | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spark | Inkling-2-Mini, DSpark 1 | 23,109 | 19.17 s | 18.99 s | 18.47 s | 53.89 s | 745 |

#### Five project files

An [earlier request](../agents.md#coding-agent-measurements) included five files and allowed up to 1,536 output tokens per turn. This is a single run.

| Device | Model and decoding | First input | Time to read call | First text after file | Both turns | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Inkling-2-Mini, DSpark 1 | 22,448 | 18.58 s | 9.25 s | 41.06 s | 494 |

## Related guides

[Images and video](../architecture/vision.md) · [Weights and packing](../architecture/weights.md) · [KV cache](../architecture/kv-cache.md) · [Coding agents](../agents.md) · [Cross-model comparisons](../benchmarks.md)
