# Gemma 4

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Use an instruction checkpoint (`-it`) for chat, thinking, function calls, images and video. For plain completion with a base checkpoint, pass `-raw` or use `Request.Prompt` in Go. The base tokenizer adds the beginning-of-sequence token. The instruction tokenizer leaves that to the chat template.

[Gemma 4 26B A4B](#gemma-4-26b-a4b) · [Gemma 4 31B](#gemma-4-31b) · [Local weight precision](#local-weight-precision) · [NVIDIA NVFP4](#nvidia-nvfp4) · [Sampling and reasoning](#sampling-and-reasoning) · [Benchmarks](#benchmarks) · [Related guides](#related-guides)

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| Gemma 4 26B A4B ([instruction](https://huggingface.co/google/gemma-4-26B-A4B-it), [base](https://huggingface.co/google/gemma-4-26B-A4B)) | 4-bit, 8-bit or source precision, routed experts | 51.64 GB each | MacBook Air M4 and DGX Spark |
| Gemma 4 31B ([instruction](https://huggingface.co/google/gemma-4-31B-it), [base](https://huggingface.co/google/gemma-4-31B)) | 4-bit, 8-bit or source precision, dense | 62.58 GB each | MacBook Air M4 and DGX Spark |
| [NVIDIA Gemma 4 26B A4B](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/tree/a19cfe00be84568a6867111c9a68c9c44fdcffe6) | NVFP4 routed experts, BF16 dense | 18.83 GB | MacBook Air M4, CPU and Metal |
| [NVIDIA Gemma 4 31B IT](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4/tree/4135a98a9b728a548947683219633b25682223ac) | NVFP4 feed-forward projections, remaining weights in source precision | 32.67 GB | MacBook Air M4, CPU |

## Gemma 4 26B A4B

Use the instruction checkpoint for chat. The base model accepts a raw completion prompt.

```sh
task run REPO=google/gemma-4-26B-A4B-it BACKEND=metal PROMPT='What is in this picture?' -- -image photo.png
task run REPO=google/gemma-4-26B-A4B BACKEND=cpu PROMPT='The capital of Italy is Rome. The capital of France is' -- -raw
```

The 26B mixture of experts supports independent `EXPERT_BITS` and `EXPERT_GROUP_SIZE` settings. For example, `BITS=8 EXPERT_BITS=4` keeps the dense matrices at 8 bits and packs the routed experts at 4 bits. The 31B model is dense. Quantization can change the next token even with greedy decoding. Use `BITS=0` when comparing outputs with the original checkpoint.

## Gemma 4 31B

The 31B checkpoint has dense feed-forward layers. Use `-thinking` for reasoning with the instruction checkpoint.

```sh
task run REPO=google/gemma-4-31B-it BACKEND=cuda PROMPT='What is 17 times 19?' -- -thinking -max-tokens 256
task server REPO=google/gemma-4-31B-it NAME=gemma BACKEND=metal
```

## Local weight precision

Both Google checkpoints support `BITS=0` (source), `BITS=8` and the default `BITS=4`. Allow about 15.8 GB for the 26B 4-bit decoder or 19.2 GB for the 31B decoder, plus the KV cache, workspace and any vision weights. Use `task inspect REPO=...` for estimates and reduce `CONTEXT` or set `KV_BITS=8` or `4` on memory-constrained devices. The [NVIDIA exports](../architecture/weights.md#nvidia-model-optimizer-exports) have fixed weight layouts.

You can also [package the model](../architecture/weights.md#standalone-packages) and load the resulting directory directly. Both base and instruction models use the same local weight options.

## NVIDIA NVFP4

These checkpoints use the [Model Optimizer format](../architecture/weights.md#nvidia-model-optimizer-exports). Use `BITS=4` or `BITS=0`. The exported KV scheme leaves [runtime cache precision](../architecture/kv-cache.md#precision) under your control.

Allow about 17.64 GB for the 26B decoder or 31.48 GB for 31B, plus runtime buffers.

```sh
task run REPO=nvidia/Gemma-4-26B-A4B-NVFP4 BACKEND=metal
task run REPO=nvidia/Gemma-4-31B-IT-NVFP4 BACKEND=cpu CONTEXT=256
```

## Sampling and reasoning

Greedy decoding is the default. With `-model-sampling`, Gemma 4 uses the preset below. See [sampling and reasoning effort](../architecture/generation.md#sampling-and-reasoning-effort) for overrides.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Gemma 4](https://huggingface.co/google/gemma-4-31B-it/blob/main/generation_config.json) | 1 | 0.95 | 64 | 0 | 0 |

Use `-reasoning-effort` in the CLI or `Request.ReasoningEffort` in Go. The values below are the settings sent to the model.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 instruction models | off | on | on | on | on | on |

## Benchmarks

### Prefill and decode

Rates are tokens/s on the [warm prompt benchmark](../benchmarks.md#current-prefill-and-decode-throughput) with FP32 KV, a 4,096-token context and eight teacher-forced decode steps per trial.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Gemma 4 26B A4B IT 4-bit | 997.58 | 2,061.98 | 1,860.11 | 37.31 |
| DGX Spark | Gemma 4 31B IT 4-bit | 291.17 | 343.31 | 308.58 | 8.08 |

```sh
task bench-prefill REPO=google/gemma-4-26B-A4B-it BACKEND=cuda
task bench-prefill REPO=google/gemma-4-31B-it BACKEND=cuda
```

## Related guides

[Images and video](../architecture/vision.md) · [Weights and packing](../architecture/weights.md) · [KV cache](../architecture/kv-cache.md) · [Coding agents](../agents.md) · [Cross-model comparisons](../benchmarks.md)
