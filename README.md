# Wingman Engine

Go inference from Hugging Face safetensors or [standalone Wingman packages](docs/architecture/weights.md#standalone-packages). Generate text, images and speech, transcribe recordings, embed multimodal inputs, rerank passages and score decisions. The core module has no third-party Go dependencies. It includes a Go CPU reference and shared kernels for native Metal and CUDA. The macOS executable embeds its Metal shaders. It needs no Python, MLX or external inference service.

## Quick start

Install [Task](https://taskfile.dev/), Go 1.23 or newer and the [tools for your device](docs/setup.md). Run this from the repository root to build the GPU CLI and check a tiny offline model. It should print `OK`.

```sh
task demo
```

See [setup](docs/setup.md) for the CPU build, model downloads, shared storage and the DGX Spark environment.

## Supported models

Each guide covers the available checkpoints, configuration and examples. The text generation guides include benchmark results and the settings used for each run.

| Text generation | Variants |
| --- | --- |
| [Qwen4](docs/models/qwen-4.md) | 35B-A3B, local 4-bit and 8-bit weights, source precision and NVIDIA NVFP4 |
| [Gemma 4](docs/models/gemma-4.md) | 26B A4B and 31B, base and instruction checkpoints, NVIDIA NVFP4 |
| [Muse Glimmer 1.5 30B](docs/models/muse-glimmer-1.5.md) | 30B INT4 and NVFP4 with matching DFlash-2 assistants |
| [Mistral 5 Nano Preview](docs/models/mistral-5.md) | NemoChonk 95B-A7B, MXFP4 experts with BF16 or INT8 dense weights |
| [Inkling-2-Mini](docs/models/inkling-2.md) | Mini with DSpark, NVFP4 and MXFP8 experts |

| Task | Models |
| --- | --- |
| Text to image | [Qwen-Image-2.1 and Qwen-Image-2.1-Turbo](docs/models/qwen-image-2.1.md) |
| Text to speech | [Voxtral-4B-TTS-2603](docs/models/voxtral.md#voxtral-4b-tts) |
| Speech to text | [Voxtral-Mini-4B-Realtime-2602](docs/models/voxtral.md#voxtral-mini-4b-realtime) and [whisper-large-v3-turbo](docs/models/whisper-large-v3-turbo.md) |
| Embeddings | [Mistral-Multimodal-Embed-1B](docs/models/mistral-multimodal-embed.md) and [jina-embeddings-v5.1-omni-small](docs/models/jina-embeddings-v5.1.md) |
| Reranking | [jina-reranker-v3.5](docs/models/jina-reranker-v3.5.md) |
| Decision scoring | [jina-decision-v1](docs/models/jina-decision-v1.md) |

## Guides

- [Run the OpenAI-compatible server](docs/server.md) and use [structured output](docs/server.md#structured-output).
- [Connect a coding agent](docs/agents.md) and measure the first tool call.
- [Use the Go API](docs/go.md) for resumable downloads, idle unloading, generation, speech and photo batches.
- [Reproduce benchmarks and compare models](docs/benchmarks.md).

## Architecture

| Topic | What it covers |
| --- | --- |
| [Native backends](docs/architecture/backends.md) | Go reference, Metal and CUDA execution, memory and kernel tests |
| [Model files and quantization](docs/architecture/weights.md) | Checkpoint formats, standalone packages, quantization and expert offloading |
| [Attention and prefill](docs/architecture/attention.md) | Sparse attention, prompt processing and GPU optimizations |
| [Sampling and speculative decoding](docs/architecture/generation.md) | Prompt formats, reasoning effort, sampling, MTP, DSpark and DFlash-2 |
| [KV cache and prompt reuse](docs/architecture/kv-cache.md) | Cache precision, paging, checkpoints, disk persistence and prefix sharing |
| [Concurrent generation and metrics](docs/architecture/serving.md) | Scheduling, continuous batching and generation metrics |
| [Images and video](docs/architecture/vision.md) | Image and video inputs, frame sampling and vision encoders |
| [Kernel layout](internal/kernels/README.md) | Source files and conventions for adding operations |
