# Wingman Engine

Go inference from Hugging Face safetensors or [standalone Wingman packages](#standalone-packages). Generate text, images and speech, transcribe recordings, embed multimodal inputs, rerank passages and score decisions. The core module has no third-party Go dependencies. It includes a Go CPU reference and shared kernels for native Metal and CUDA. The macOS executable embeds its Metal shaders. It needs no Python, MLX or external inference service.

[Supported models](#supported-models) · [Setup](#setup) · [Gemma 4](#gemma-4) · [Jina](#jina) · [Speech](#speech) · [Text to image](#text-to-image) · [Coding agents](#coding-agents) · [Model files](#model-files-and-quantization) · [Sampling](#sampling-and-reasoning-effort) · [Prefill and decode](#current-prefill-and-decode-throughput) · [MTP and DFlash-2 results](#speculative-decoding-measurements) · [Prompt reuse](#prompt-reuse) · [OpenAI server](#wingman-server)

## Supported models

| Model | Text weights | Source download | Tested device |
| --- | --- | ---: | --- |
| Gemma 4 26B A4B ([instruction](https://huggingface.co/google/gemma-4-26B-A4B-it), [base](https://huggingface.co/google/gemma-4-26B-A4B)) | 4-bit, 8-bit or source precision, routed experts | 51.64 GB each | MacBook Air M4 and DGX Spark |
| Gemma 4 31B ([instruction](https://huggingface.co/google/gemma-4-31B-it), [base](https://huggingface.co/google/gemma-4-31B)) | 4-bit, 8-bit or source precision, dense | 62.58 GB each | MacBook Air M4 and DGX Spark |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | Pack locally to 4 or 8 bits, or keep source precision | 113.66 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |
| [NVIDIA Gemma 4 26B A4B](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/tree/a19cfe00be84568a6867111c9a68c9c44fdcffe6) | NVFP4 routed experts, BF16 dense | 18.83 GB | MacBook Air M4, CPU and Metal |
| [NVIDIA Gemma 4 31B IT](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4/tree/4135a98a9b728a548947683219633b25682223ac) | NVFP4 feed-forward projections, remaining weights in source precision | 32.67 GB | MacBook Air M4, CPU |
| [NVIDIA Qwen4-35B-A3B](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) | NVFP4 routed experts, FP8 lexical table, original predictor | 46.91 GB | MacBook Air M4, CPU and Metal |
| [Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | Original fractional INT4, higher-precision activations | 16.05 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | Original E2M1 weights with E4M3 block scales | 17.43 GB | MacBook Air M4, MacBook Pro M4 Max and DGX Spark |
| [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Original MXFP4 experts with BF16 or locally packed INT8 dense weights | 63.33 GB | MacBook Pro M4 Max and DGX Spark |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Original NVFP4 and MXFP8 experts, BF16 dense weights | 20.19 GB including DSpark | DGX Spark |
| [Tiny Qwen4 fixture](internal/testmodel/write.go) | Deterministic chat reply of `OK` | Generated offline | `task demo` |

The models above generate text. Their [vision encoders](#images-and-video) support questions about images and, for Gemma 4, Qwen4 and Muse, video. [Qwen-Image-2.1 and Turbo](#text-to-image) generate PNG images from text. [Chatterbox Turbo and Whisper large-v3-turbo](#speech) synthesize and transcribe speech. The [Jina models](#jina) have separate inference methods for embeddings, reranking and decisions.

On Metal and CUDA, [speculative decoding](#speculative-decoding) is optional. The Qwen4, Mistral 5 and Inkling snapshots include a predictor. Each Muse variant has a separate DFlash-2 assistant. The CPU reference supports ordinary decoding.

## Setup

Run the Mac examples from the project root with [Task](https://taskfile.dev/), Go 1.23+, curl and Xcode Command Line Tools. The [server module](server/go.mod) requires Go 1.27.5 or later and pins both Wingman and the engine. Only this repository needs to be cloned.

`task run` and `task server` fetch missing files for `REPO` in the shared model directory. Use `MODEL=/path/to/snapshot` to load an existing directory. GPU builds require cgo. The core and CPU binaries also build with `CGO_ENABLED=0`.

For a first local check, `task demo` builds the GPU CLI and runs a tiny offline checkpoint. It should print `OK`. For an agent, start one of the [servers below](#coding-agents) and keep it running between tool calls.

```sh
task demo
bin/wingman models-dir
bin/wingman weights-dir
```

### Gemma 4

Use an instruction checkpoint (`-it`) for chat, thinking, function calls, images and video. For plain completion with a base checkpoint, pass `-raw` or use `Request.Prompt` in Go. The base tokenizer adds the beginning-of-sequence token. The instruction tokenizer leaves that to the chat template.

```sh
task run REPO=google/gemma-4-26B-A4B-it BACKEND=metal PROMPT='What is in this picture?' -- -image photo.png
task run REPO=google/gemma-4-31B-it BACKEND=cuda PROMPT='What is 17 times 19?' -- -thinking -max-tokens 256
task run REPO=google/gemma-4-26B-A4B BACKEND=cpu PROMPT='The capital of Italy is Rome. The capital of France is' -- -raw
task server REPO=google/gemma-4-31B-it NAME=gemma BACKEND=metal
```

Both Google checkpoints support `BITS=0` (source), `BITS=8` and the default `BITS=4`. Allow about 15.8 GB for the 26B 4-bit decoder or 19.2 GB for the 31B decoder, plus the KV cache, workspace and any vision weights. Use `task inspect REPO=...` for estimates and reduce `CONTEXT` or set `KV_BITS=8` or `4` on memory-constrained devices. The [NVIDIA exports](#nvidia-model-optimizer-exports) have fixed weight layouts.

The 26B mixture of experts supports independent `EXPERT_BITS` and `EXPERT_GROUP_SIZE` settings. For example, `BITS=8 EXPERT_BITS=4` keeps the dense matrices at 8 bits and packs the routed experts at 4 bits. The 31B model is dense. Quantization can change the next token even with greedy decoding. Use `BITS=0` when comparing outputs with the original checkpoint.

### Jina

Each model runs on `cpu`, `metal` and `cuda`. The links below include Jina's model cards and license terms. The download script preserves the task adapters under `adapters/`. All preprocessing, model execution and scoring run locally.

| Checkpoint | Download | CLI | Go method | HTTP POST |
| --- | ---: | --- | --- | --- |
| [jina-embeddings-v5.1-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-small) | 4.28 GB | `embed` | `Embed` | `/v1/embeddings` |
| [jina-reranker-v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | 1.21 GB | `rerank` | `Rerank` | `/v1/rerank` |
| [jina-decision-v1](https://huggingface.co/jinaai/jina-decision-v1) | 51.65 GB | `decide` | `Decide` | `/v1/decisions` |

`task run` selects the command from the snapshot name. For a custom directory, pass both `REPO=jinaai/...` and `MODEL=/path/to/snapshot`, or use the corresponding `bin/wingman` subcommand with `-model /path/to/snapshot`. Embeddings and reranking use source weights (`Options.Bits = 0`). Decision uses the Gemma 4 26B backbone with a dedicated scoring head and accepts the same weight and KV settings.

```sh
task run REPO=jinaai/jina-embeddings-v5.1-omni-small BACKEND=metal -- \
  -input 'Where is Bern?' -prompt-name query -dimensions 256
bin/wingman embed -backend metal -input 'Swiss cities' -image bern.png -fuse
bin/wingman embed -backend metal -video tour.mp4 -audio guide.wav
bin/wingman embed -backend metal -pdf guide.pdf
task run REPO=jinaai/jina-reranker-v3.5 BACKEND=cpu -- \
  -query 'Where is Bern?' -document 'Bern is in Switzerland.' -document 'Paris is in France.' -top-n 1
```

Each `-input`, `-image`, `-video`, `-audio` or `-pdf` produces one vector. Add `-fuse` to embed the ordered inputs together. Select `-task retrieval` (default), `classification`, `clustering` or `text-matching`. Use `-prompt-name query` for searches and `document` (default) for indexed content and non-retrieval tasks. The engine takes the requested prefix of the 1,024-dimensional vector before L2 normalization. It truncates text-only prompts at the context limit (default 32,768 tokens) and rejects oversize media prompts.

The CLI uses FFmpeg (`ffprobe` and `ffmpeg`) to select up to 32 uniformly spaced frames from a local video and `ffmpeg` to decode audio. To include a video's soundtrack, pass the same file to `-video` and `-audio` with `-fuse`. PDF input uses Poppler's `pdftoppm` to render each page at 150 dpi. The pages share one context and produce a single embedding.

The Go and HTTP APIs use every supplied frame, up to 600. Set `FPS` to their sample rate. Omni assumes 24 fps if you omit it. Supply mono 16 kHz audio as `[]float32` (321 to 480,000 samples, up to 30 seconds). A single `EmbeddingInput` can hold text, image, video and audio in that order. Use `EmbeddingInput.Parts` for a different order or multiple images such as rendered pages.

The reranker scores passages together in groups of up to 125. It truncates the query at 1,024 tokens and each passage at 8,192 tokens. Results include the original text and zero-based document indices. Relevance scores are cosine similarities and can be negative. Use `-instruction` for additional guidance and `-return-embeddings` to include the selected document vectors.

For long text inputs on CUDA, set `WINGMAN_CUDA_FP16=1` to enable fused attention for embeddings and reranking. This path uses FP16 operands and FP32 accumulation on supported Tensor Cores. These DGX Spark measurements include model loading and one CLI request per run.

| Workload | Default | `WINGMAN_CUDA_FP16=1` | Difference from default |
| --- | ---: | ---: | --- |
| Omni classification, 32,768 tokens | 249.9 s | 23.7 s | Largest absolute change across 1,024 components was 0.000030 |
| Rerank 16 passages, 131,584 tokens across two blocks | 1,494.0 s | 106.5 s | Identical ordering, all scores within 0.000344 |

Decision accepts a JSON file via `-input` or reads standard input. Use `choice` for named options, `noul` for a yes/no probability and `score` for the expected zero-based index of an ordered scale. Each question is evaluated separately against the shared state.

```sh
task run REPO=jinaai/jina-decision-v1 BACKEND=metal -- -input - <<'JSON'
{
  "state": "The latest deploy failed. Customers cannot publish.",
  "questions": {
    "team": {"type":"choice","instructions":"Who should help?","criteria":{"billing":"Charges and refunds","support":"Technical failures"}},
    "blocked": {"type":"noul","instructions":"Is the customer blocked?"},
    "severity": {"type":"score","instructions":"Rate the impact.","criteria":["none","minor","major","critical"]}
  }
}
JSON
```

Use `task verify REPO=jinaai/jina-reranker-v3.5` to check a download and `task test-model REPO=jinaai/jina-reranker-v3.5 BACKEND=cpu` to check inference. Substitute any checkpoint above. See [Jina HTTP requests](#jina-http-requests) for server examples.

### Speech

Both models run locally on CPU, Metal and CUDA with source weights (`BITS=0`). Choose `BACKEND=cpu` on any host, `BACKEND=metal` on macOS or `BACKEND=cuda` on Linux with NVIDIA CUDA. Task selects source weights and the matching command automatically.

| Checkpoint | Command | Audio | Download |
| --- | --- | --- | ---: |
| [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | `speech` | English text to mono 24 kHz WAV | 3.03 GB including Perth |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | `transcribe` | Multilingual speech to text, with optional segment times | 1.62 GB |

Generate a recording and transcribe it on the same machine.

```sh
task run REPO=ResembleAI/chatterbox-turbo BACKEND=metal \
  PROMPT='The train to Paris leaves at nine.' -- -output /tmp/train.wav
task run REPO=openai/whisper-large-v3-turbo BACKEND=metal -- \
  -input /tmp/train.wav -timestamps
```

The CLI accepts a local WAV file or `-` for stdin. It mixes channels and resamples PCM and floating-point WAV in Go. Compressed input such as MP3, FLAC, Opus and M4A uses FFmpeg on `PATH`. The CLI accepts up to 256 MiB per file and one hour of audio for transcription. The binaries also work in a pipe after both snapshots are installed.

```sh
bin/wingman speech -backend metal -input 'Good morning! [chuckle] How are you?' -output - | \
  bin/wingman transcribe -backend metal -input - -language en
```

**Chatterbox Turbo** uses its built-in voice by default. Add `-reference voice.wav` to condition one request on a recording you have permission to use. Supply more than five seconds of clear speech. The CLI and server accept up to one minute and the model uses the first 15 seconds. The CLI and server use temperature 0.8, top-k 1,000, top-p 0.95 and repetition penalty 1.2. Set `-temperature 0` for greedy speech codes. The seed also controls the waveform noise.

The text limit is 1,024 GPT-2 tokens per request. The engine divides longer paragraphs into passages of about 72 tokens, preferring sentence boundaries. Each passage uses the same voice and has a limit of 1,000 speech codes, about 40 seconds. Set `-max-tokens` to limit speech codes across the whole request. The model produces 25 codes per second and adds 120 ms of silence to each passage.

The [Chatterbox manifest](scripts/chatterbox-turbo-files.txt) selects the T3 Turbo, S3Gen MeanFlow and speaker checkpoints, the tokenizer and built-in voice. It also downloads the [Perth watermark encoder](https://github.com/resemble-ai/Perth) from a pinned Resemble AI revision. The engine verifies the two PyTorch archive hashes and reads only the required tensor data. A standalone Hugging Face snapshot lacks the separate Perth checkpoint. In that case the CLI and server warn that audio is unwatermarked. Use `task download REPO=ResembleAI/chatterbox-turbo MODEL=/path/to/snapshot` to add missing files. `task inspect` reports `Watermark` when Perth is available. See the [Resemble AI license](internal/chatterbox/LICENSE).

**Whisper** detects the language by default. Set `-language de` for German or supply another Whisper language code. Use `-prompt` for a short prior transcript or spellings of names. Output defaults to plain text. `-json` adds language and duration in seconds. `-timestamps` also returns segment start and end times. The decoder uses greedy transcription and 30-second windows, revisiting an unfinished segment at the next window. It does not perform translation, speaker identification or word alignment.

The [Whisper manifest](scripts/whisper-large-v3-turbo-files.txt) uses OpenAI's original safetensors and tokenizer. The implementation requires no GGML conversion or external inference process. The GPU backends run Whisper encoder and decoder projections and attention, the T3 decoder, S3Gen attention, convolution and vocoder projections, and Perth convolutions. Go handles file decoding, spectral transforms, sampling, reference preprocessing and some normalization and speaker operations. Floating-point differences can change sampled speech.

Use `task verify REPO=...` to verify either download and `task test-model REPO=... BACKEND=...` to check it against a [synthetic recording](testdata/speech.wav). Both checks run independently for each model. See [speech HTTP requests](#speech-http-requests) and [speech in Go](#speech-in-go).

### Text to image

Use `wingman image` for generation. The default model is [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (32.45 GB). The download preserves the Diffusers directories. If you already have the snapshot, pass its path with `-model`.

```sh
task download REPO=Qwen/Qwen-Image-2.1-Turbo
task verify REPO=Qwen/Qwen-Image-2.1-Turbo
task gpu
bin/wingman image -backend metal -seed 42 -width 256 -height 256 -output apple.png \
  -prompt 'A single bright red apple with a green leaf, centered on a white background, studio photograph.'
```

Turbo uses the eight noise levels in `model_index.json`. For [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (33.13 GB), download with `REPO=Qwen/Qwen-Image-2.1` and pass `-model Qwen-Image-2.1`. Its resolution-dependent schedule defaults to 40 steps. Only the original model accepts a different step count. The [Qwen examples](https://github.com/QwenLM/Qwen-Image-2.1#quick-start) include prompts for transparent backgrounds. Wingman preserves the alpha channel. Image editing is unsupported.

The CLI defaults to 512 × 512 and writes `image.png`. Both dimensions must be multiples of 32 with at most 4,096 pixels per side and 5,242,880 pixels total. The decoder blends overlapping tiles above 512 pixels. Use `inspect` to check `ImageGeneration` and `task test-model REPO=Qwen/Qwen-Image-2.1-Turbo` to generate a small test image in memory.

On Linux with NVIDIA CUDA, build with `task gpu BACKEND=cuda` and pass `-backend cuda`. The CLI and Go API default to `cpu`, which uses Accelerate on macOS with cgo. Pure Go builds are slower. The server uses the backend passed at startup. `task server` selects Metal on macOS and CUDA on Linux.

The [Go implementation](internal/qwenimage) caches the prompt keys and values for all steps. Both GPU backends run the text and diffusion projections, attention, gated feed-forward layers and decoder convolutions. For grids up to 4,096 latent patches (1,024 × 1,024 pixels), the transformer also keeps intermediate activations on the GPU between layers. Larger grids use smaller projection batches. On Apple silicon, large matrix products use Metal Performance Shaders with FP32 activations and FP16 or FP32 weights. The CPU handles tokenization, the sampling schedule, decoder spatial attention and PNG encoding. A seed controls the starting noise. Floating-point differences between backends can change pixel values.

Use the original Diffusers files for all precision settings. To reduce GPU memory use, add `-bits 8` or `-bits 4` to `wingman image`. The GPU packs eligible diffusion matrices during loading and caches them within a device memory budget. The text encoder, decoder and small projections retain their source weights. The numbers below count only the eligible Turbo matrices, including their scales and offsets. The download size stays the same.

| CLI option | Diffusion matrix storage | Format |
| --- | ---: | --- |
| `-bits 0` (default) | 14.23 GB | Source BF16 |
| `-bits 8` | 8.00 GB | Affine INT8, groups of 64 |
| `-bits 4` | 4.45 GB | Affine INT4, groups of 32 |

Quantization can change the composition, especially at 4 bits. It may also add time when the source matrices already fit in memory. Use `ImageRequest.Bits` in Go or `-image-bits` on the server, for example `task server REPO=Qwen/Qwen-Image-2.1-Turbo NAME=turbo -- -image-bits 8`. The server's `-bits` setting applies to language models.

```go
img, err := engine.GenerateImage(ctx, engine.DefaultImageModel, engine.ImageRequest{
    Backend: "metal",
    Prompt: "A watercolor of a red biplane over the Swiss Alps",
    Width: 512, Height: 512, Seed: 42,
})
```

The [server](#wingman-server) exposes one image model at a time and returns a base64-encoded PNG. Start it with `task server REPO=Qwen/Qwen-Image-2.1-Turbo NAME=turbo`, then run this request in another shell.

```sh
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"turbo","prompt":"A watercolor fox","resolution":"0.5K","aspect_ratio":"1:1"}' \
  | jq -r '.data[0].b64_json' | base64 -d > fox.png
```

Wingman uses `size` or `aspect_ratio` for proportions and `resolution` for the approximate pixel count of a square image (`0.5K`, `1K` or `2K`). The server rounds each dimension to the nearest 32 pixels and picks a fresh seed per request. Use the CLI or Go API to specify exact dimensions and a seed.

### Images and video

Run `bin/wingman inspect -model NAME` to check the `Image` and `Video` fields for a local snapshot. The encoder and projector are in the original safetensors. Text requests only read their headers.

| Checkpoint | Image input | Video input |
| --- | --- | --- |
| Gemma 4 26B A4B and 31B | Yes, up to 280 visual tokens | Yes, up to 70 tokens per frame |
| Jina embeddings v5.1 Omni Small | Yes | Yes |
| Qwen4-35B-A3B | Yes, up to 1,024 visual tokens | Yes |
| Muse Glimmer INT4 and NVFP4 | Yes, up to 4,096 visual tokens | Yes |
| Mistral 5 Nano Preview | Yes, up to 1,540 pixels per side after resizing | No |
| Inkling-2-Mini | Yes, padded to a 40-pixel grid | No |
| Tiny demo | No | No |

Pass local files in the order they should appear before the question. The CLI accepts PNG, JPEG and GIF (first frame) with `-image`. For chat, `-video` uses FFmpeg to sample at two frames per second and fit each frame into 672 × 672 pixels. Gemma 4 selects up to 32 evenly spaced frames. [Jina embeddings](#jina) use a separate sampling procedure.

```sh
bin/wingman run -backend metal -image screenshot.png -prompt 'Read the error message.'
bin/wingman run -backend metal -image before.jpg -image after.jpg -prompt 'What changed?'
bin/wingman run -backend metal -context 8192 -video clip.mp4 -prompt 'Describe what happens in order.'
```

In Go, use `Message.Parts` for ordered content in user messages or tool results. Leave `Message.Text` empty when supplying parts. In this example `photo` is an `image.Image` and `frames` is a slice of equally sized `image.Image` values already sampled in playback order.

```go
req := engine.Request{
    Messages: []engine.Message{{Role: "user", Parts: []engine.Part{
        {Image: photo},
        {Text: "When does this object appear in the clip?"},
        {Video: frames, FPS: 2},
    }}},
    MaxTokens: 128,
}
```

For generation, `Part.FPS` describes the supplied frames and defaults to 2. [Jina embeddings](#jina) default to 24 fps when the sample rate is missing. Qwen4 and Muse encode pairs of frames, repeat an odd final frame and insert timestamps. Each pair costs up to 256 visual tokens plus delimiters and time. A clip can have up to 600 sampled frames. The CLI limits all decoded attachments together to about 134 million pixels. Choose a context large enough for the visual tokens, text and reply. A prompt that fills the context fails before the encoder runs.

The OpenAI server accepts still images via `image_url` in Chat Completions and `input_image` in Responses. Use a base64 data URL such as `data:image/png;base64,...` within the server's 4 MiB request limit. Use the CLI or Go API for video.

The [encoder](internal/vision) uses the same backend as the language model. Select `-backend metal` or `-backend cuda` to run patch projection, attention, feed-forward layers and the final vision projector on the GPU. This applies to still images and sampled video frames. The CPU handles decoding, resizing, patch layout, normalization, rotary positions and attention heads wider than 128 channels. The CPU backend uses Accelerate on macOS with cgo and portable Go elsewhere. On an M4, Accelerate can be faster than Metal for small images.

The GPU attention kernel adapts [ds4's Qwen vision attention](https://github.com/antirez/ds4/blob/main/metal/qwen4_vision.metal) to a shared Metal and CUDA implementation. It keeps frames and attention windows separate. Matrix kernels cover the head widths of the supported encoders: Metal shares each tile of keys and values between up to 64 queries, and CUDA uses tensor cores with two BF16 planes per operand. Other shapes use the four-query kernel. Intermediate activations stay on the GPU between encoder layers. A matching cached prompt skips encoding its cached frames. Changing pixels or their positions invalidates the saved prefix. For an explicit cache boundary inside a message with parts, use the one-based `CacheControl.ThroughPart` with `ThroughMessage`.

The Qwen4 spatial positions and Mistral image row separators follow the layouts in [ds4](https://github.com/antirez/ds4/blob/main/ds4.c). The [Qwen4 processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/processing_qwen4.py) and [Muse processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/processing_muse_glimmer.py) specify how to mark video frames and timestamps.

### Shared model directory

Downloads, the CLI, the server and the Go API use one directory per checkpoint, for example `~/.wingman/models/Qwen4-35B-A3B`. The first nonempty setting wins.

| Setting | Directory containing all models |
| --- | --- |
| `WINGMAN_MODELS` | `$WINGMAN_MODELS` |
| `WINGMAN_HOME` | `$WINGMAN_HOME/models` |
| Neither set | `$HOME/.wingman/models` |

You can export either variable in your shell or pass it to Task, for example `task inspect WINGMAN_HOME=/data/wingman`. A value passed to Task takes precedence over that same variable in the shell.

Use a snapshot name such as `-model Inkling-2-Mini` or `-dflash2 Muse-Glimmer-1.5-30B-INT4-assistant` to load from that directory. A path such as `./my-model` or `/data/my-model` takes precedence. Omitting `-model` selects Qwen4-35B-A3B. The native binaries only read local checkpoints.

Packed weights go in `$WINGMAN_HOME/cache/weights`, normally `~/.wingman/cache/weights`. `WINGMAN_MODELS` changes only the snapshot location. Use `-cache /path` or `engine.Options.CacheDir` to override the weights directory. Set it to `-` to disable the disk cache. The KV cache stays in memory. Different symlinks to the same snapshot share the packed weights. The cache keys include each shard’s resolved path and modification time, so a moved or replaced shard can require a new pack.

In another Go app, import `github.com/adrianliechti/wingman-engine` as `engine`. The functions `engine.HomeDir()`, `engine.ModelsDir()`, `engine.ModelPath("Inkling-2-Mini")` and `engine.WeightsDir()` return `(string, error)` and leave the filesystem unchanged. From a shell, run `bin/wingman models-dir` and `bin/wingman weights-dir`.

```sh
task download REPO=thinkingmachines/Inkling-2-Mini
bin/wingman inspect -model Inkling-2-Mini
WINGMAN_HOME=/data/wingman task inspect
WINGMAN_MODELS=/mnt/models task inspect REPO=thinkingmachines/Inkling-2-Mini
```

### Spark environment

On the configured Spark, start each shell with the following commands. Go and Task live under `/data/wingman/tools` and the model snapshots are shared under `/data/wingman/models`.

```sh
ssh -t ThinkStation
cd /data/wingman/engine
export PATH=/data/wingman/tools/go/bin:/data/wingman/tools/bin:/usr/local/cuda/bin:$PATH
export WINGMAN_HOME=/data/wingman
export CUDA_ARCH=sm_121a
```

Run `task test-gpu` to check the device using small local fixtures. With the default Qwen4 snapshot installed on the Mac, run `task test-gpu && task test-model && task bench` to check the device, verify an actual reply and measure throughput.

## Coding agents

**Start with Qwen4.** With 17 tools and 125,975 uncached tokens, Qwen4 returned the complete `read(paths.go)` call in **2m 32s on the M4 Max** and **52s on the Spark**. At 257,047 tokens it took **5m 21s** and **2m 02s**. These are [medians from a ready server](#128k-and-256k-coding-on-the-m4-max-and-spark) using INT8 KV on the Mac and FP32 KV on the Spark.

Keep the server running so tool results can reuse the prompt. The input, tool calls, results and replies share the context window. Packing weights on disk saves conversion time across restarts. Conversation state lives in the running engine. See [model startup](#model-startup), the [short coding comparison](#coding-agent-comparison), [how to repeat the benchmark](#repeat-the-first-tool-call) and [time to first token on the Air](#time-to-first-token-on-the-m4-air).

1. Start one server from the [Qwen4](#qwen4), [Muse](#muse-glimmer-15-30b), [Mistral](#mistral-5-nano-preview) or [Inkling](#inkling-2-mini) section. On the Spark, first set the [environment](#spark-environment).
2. For a server on the Spark, keep an SSH tunnel open in a second terminal on the Mac. For local Metal, skip this step.

   ```sh
   ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8081:127.0.0.1:8081 ThinkStation
   ```

3. From a checkout of this project on the Mac, run the [Wingman Agent CLI](https://github.com/adrianliechti/wingman-agent) in another terminal. Use the installed agent executable `wingman`. The engine’s own `bin/wingman` runs single completions. Match `--model` to the server’s `NAME`. The placeholder key selects the OpenAI provider on the local, unauthenticated endpoint.

   ```sh
   env -u WINGMAN_URL OPENAI_BASE_URL=http://127.0.0.1:8081/v1 OPENAI_API_KEY=local \
     wingman exec --model qwen4-35b-a3b --effort none --ephemeral \
     'Use the read tool once on paths.go. Explain where snapshots and packed weights live. Do not run commands or edit files.'
   ```

For an interactive session, use `wingman --model qwen4-35b-a3b --effort none` with the same environment. Keep the tool list, instructions and earlier messages stable. Send the full history in order. The engine checks matching tokens even without a cache key. A different conversation can evict the current one. See [prompt reuse](#prompt-reuse) and [the measured tool exchange](#coding-agent-measurements).

### Coding agent measurements

For the current 17-tool request, see the [model comparison](#coding-agent-comparison), [128K and 256K timings](#128k-and-256k-coding-on-the-m4-max-and-spark) and [replay commands](#repeat-the-first-tool-call).

In an earlier test, we replayed the same Wingman Agent request through `/v1/responses` with 17 tools, five project files, greedy decoding, effort `none` and up to 1,536 output tokens per turn. Each server had an empty prompt cache and a 131,072-token capacity. We checked that the first turn called `read` once for `paths.go`. We returned the numbered file contents, then checked the answer about snapshot precedence and the packed weight cache. The harness ran no model-generated commands.

| Device | Model and decoding | First input | Time to read call | First text after file | Both turns | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX Spark | Qwen4 INT4, MTP 2 | 18,268 | 9.16 s | 0.45 s | 16.73 s | 366 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, MTP 1 | 17,833 | 15.64 s | 3.90 s | 23.71 s | 248 |
| DGX Spark | Inkling-2-Mini, DSpark 1 | 22,448 | 18.58 s | 9.25 s | 41.06 s | 494 |
| DGX Spark | Muse INT4, INT24 decode, DFlash-2 tree with 11 proposals | 17,232 | 20.50 s | 4.34 s | 29.68 s | 329 |
| DGX Spark | Muse NVFP4, DFlash-2 tree with 3 proposals | 17,232 | 22.93 s | 6.84 s | 39.38 s | 334 |
| MacBook Air M4 | Qwen4 INT4, ordinary | 18,268 | 97.66 s | 4.17 s | 109.19 s | 179 |
| MacBook Air M4 | Qwen4 INT4, MTP 2 | 18,268 | 117.45 s | 4.22 s | 127.07 s | 179 |
| MacBook Air M4 | Qwen4 INT4, expert groups of 64, ordinary | 18,268 | 110.32 s | 4.74 s | 128.50 s | 295 |
| MacBook Air M4 | Qwen4 INT4, expert groups of 64, MTP 2 | 18,268 | 104.27 s | 4.23 s | 117.56 s | 295 |
| MacBook Air M4 | Muse INT4, DFlash-2 tree with 7 proposals | 17,232 | 558.58 s | 52.85 s | 635.14 s | 329 |

The two Spark Muse rows and both Mac Qwen4 rows with groups of 64 report the median of three runs for each timing. Other rows show one run. On the Air we used INT8 KV for Qwen4 with 256-token batches for the default groups and 512-token batches for groups of 64. Both configurations produced the correct tool call and directory explanation. Reply lengths differed, so use the [fixed-length tests](#qwen4-weight-precision-on-the-dgx-spark) to compare throughput.

The first timing measures the wait for a validated call. The second starts when the file goes back to the server. Every follow-up reused the entire initial prompt. Totals exclude server startup and reading the file. Tokenizers, private reasoning and answer lengths vary by model. See [Metal timings and a cached retry](#128k-coding-agent-test-on-metal), [the full window on Metal](#full-window-test-on-metal), [128K on the Spark](#filling-a-128k-window) and [why the first call takes longer](#why-the-first-tool-call-takes-longer).

## Qwen4

### MacBook Air M4 (32 GB)

Allow about 136 GB of disk space for the snapshot and the first 4-bit conversion. Keep the source files on a local SSD for the n-gram table. For higher precision, `BITS=8 EXPERT_BITS=4` uses 23.49 GB for the model. See [weight precision measurements](#qwen4-weight-precision-on-the-dgx-spark). A fully 8-bit model exceeds this Mac’s memory. For a large window, see the [128K coding agent test](#128k-coding-agent-test-on-metal). Run one full model at a time on a 32 GB Mac. A desktop app and a separate benchmark can share the on-disk packs while each reserves GPU memory and a KV cache.

For a coding session like the [18K exchange](#128k-coding-agent-test-on-metal), start with the default 32-value expert groups, 256-token batches and ordinary decoding.

```sh
WINGMAN_METAL_BATCH=256 task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen4-35b-a3b \
  BACKEND=metal BITS=4 KV_BITS=8 CONTEXT=131072 LISTEN=127.0.0.1:8081
```

For longer replies, adding `-- -mtp -draft-tokens 2` can speed up [generation](#speculative-decoding-measurements). The predictor needs extra memory as the conversation grows. With the default groups and MTP, macOS reported memory pressure at a batch of 256 and we stopped a 512-token run after sustained warnings. A 1,024-token batch ran out of GPU memory.

For a conversation likely to **fill 128K**, use the [full-window settings](#full-window-test-on-metal) below. These use ordinary decoding and 64-value groups for the routed experts. They leave more room for history. Changing group size can change the answer and requires a separate [expert pack](#model-files-and-quantization).

`CONTEXT=131072` lets a conversation grow to 128K. The [wait for the first token](#time-to-first-token-on-the-m4-air) depends on how much uncached input you send. Start with the task, relevant tools and a few files. Let the agent read more as needed. Keep the server running and append tool results to the same conversation so it can [reuse the prefix](#prompt-reuse).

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

Use the [Wingman Agent command](#coding-agents) in another terminal for a short request, or [send a large source tree](#128k-and-256k-coding-on-the-m4-max-and-spark) to exercise most of the window. The time to the first tool call depends on how many uncached tokens the agent sends.

### DGX Spark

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

## Muse Glimmer 1.5 30B

### MacBook Air M4 (32 GB)

Use the INT4 checkpoint on this Mac. Its text weights occupy about 14.37 GB and retain their trained scales and offsets. The INT4 and NVFP4 repositories contain different trained checkpoints. The loader reads the original normalization offsets from safetensors and adds one in FP32, matching the [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L100-L113). The [Unsloth conversion notes](https://unsloth.ai/docs/models/muse-glimmer) cover a separate GGUF layout.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
WINGMAN_METAL_BATCH=512 task server REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 NAME=muse \
  BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-INT4-assistant -draft-tree -draft-tokens 7
```

On this Air the 17-tool request spent 550.25 seconds reaching the first sampled token and another 8.32 seconds completing the call. For interactive coding use Qwen4 locally or serve Muse from the Spark. [The same prompt on MLX](#muse-on-the-air) also spent most of its time on prefill.

### DGX Spark

Start with INT4 and the matching assistant. On the 17-tool request, the [11-candidate tree](#muse-dflash-2) finished both turns in 29.68 seconds. The 15-candidate tree took 30.49 seconds. Both are medians of three runs. A seven-guess chain took 31.93 seconds in one run. All three settings returned the same 329-token answer and reused 17,233 of 17,865 tokens on the second turn. See also [sampled code generation](#sampled-generation).

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
WINGMAN_CUDA_MUSE_INT24=1 task server REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 NAME=muse \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-INT4-assistant -draft-tree -draft-tokens 11
```

Use the NVFP4 assistant with the NVFP4 target. The command below uses the checkpoint's E2M1 weights and higher-precision activations.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
task server REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 NAME=muse \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -dflash2 Muse-Glimmer-1.5-30B-NVFP4-assistant -draft-tree -draft-tokens 3
```

On a Spark build with `CUDA_ARCH=sm_121a`, add **both** `WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1` for faster NVFP4 prefill. The [projection dispatcher](internal/kernels/projection/dispatch.cuh) uses native FP4 Tensor Cores for calibrated feed-forward projections in prompt batches of at least 64 tokens. Other wide projections and fused attention can use FP16 operands with FP32 accumulation. Decode and verification keep higher-precision activations. This can change the answer. Check agreement with `task bench-activations MODEL=Muse-Glimmer-1.5-30B-NVFP4 BACKEND=cuda`.

With only `WINGMAN_CUDA_FP4=1`, calibrated layers also use FP4 inputs during decode and verification, and attention keeps its FP32 reductions. At 16,384 input tokens on the Spark, this mode processed 427 tokens/s. The default processed 919 and the combination processed 1,422 in single runs. The [coding replay](#coding-agent-comparison) also measures time spent generating the answer.

At 130,944 input tokens with FP32 KV, prefill went from 698 tokens/s by default to 971 with both switches. Decode stayed near 3.9 tokens/s and the greedy replies differed. On a separate 4,096-token prompt with 192 teacher-forced steps, FP16 + FP4 agreed with the default's top choice 185 times (mean KL 0.002417 nats). FP4 alone agreed 167 times (0.039829 nats). Reproduce the [precision check](#cuda-activation-precision) with `PREFILL=4096 DECODE=192`.

## Mistral 5 Nano Preview

### MacBook Air M4 (32 GB)

The language weights require at least 53.62 GB. The M4 runs the small Metal test fixture. Use the Spark for the full model. With a local snapshot, `task inspect REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview` reads just the headers.

### DGX Spark

Use `BITS=8` for chat on this Spark. On first open the engine packs the large dense matrices, embedding and output head into INT8 and caches them locally. This keeps the original MXFP4 experts, router and small projections. The resulting text weights occupy 53.62 GB. Allow about 5.6 GB of extra disk space. Use `BITS=4` or `BITS=0` for the original 57.92 GB mix of BF16 and MXFP4. See the [precision results](#mistral-5-weight-precision-on-the-dgx-spark).

This checkpoint uses a Tekken tokenizer. The default low reasoning effort can still generate many private tokens before the visible response. Use `wingman --model mistral --effort high` in the agent or `-thinking` with the standalone CLI for high effort. The first 2,048 tokens use ordinary causal attention. Beyond that, the learned indexer chooses 2,048 keys per token across the full history. The target and the MTP predictor use separate indexer caches. This follows [ds4’s Mistral 5 reference](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L73679-L73757) with FP32 index keys. `-context` reserves memory up front. The checkpoint’s advertised context length is larger than the contexts benchmarked here.

```sh
WINGMAN_CUDA_FP16=1 task server REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview NAME=mistral \
  BACKEND=cuda BITS=8 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -mtp -draft-tokens 1
```

One MTP guess finished the two turns in 23.71 seconds. Ordinary decoding took 27.31 seconds. Both returned the same 248-token reply.

## Inkling-2-Mini

### DGX Spark

Use `BITS=4` with the pinned [Inkling files](scripts/inkling-files.txt). The text decoder uses 18.89 GB of weights. It keeps the trained NVFP4 experts in the first 20 layers and MXFP8 experts in the last four. Three passes through the 12 middle layers share weights. Each of the 48 layer visits has its own KV cache and convolution state. At 4,096 tokens, FP32 KV uses 1,216 MiB with the predictor off.

```sh
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task server REPO=thinkingmachines/Inkling-2-Mini NAME=inkling \
  BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=131072 LISTEN=127.0.0.1:8081 \
  -- -mtp -draft-tokens 1
```

One DSpark guess reduced the exchange from 48.75 to 41.06 seconds with the same reply. FP16 enables fused attention. The [native kernels](internal/kernels/experts/inkling_fp4.cuh) use NVFP4 or MXFP8 expert inputs to match each layer on chunks of at least 512 tokens. Shorter chunks, verification and decoding keep higher-precision expert inputs. Both switches use the same weights. See the [speed](#current-prefill-and-decode-throughput) and [precision](#cuda-activation-precision) measurements.

Wingman explicitly selects effort `0` for interactive use. In the agent, `--effort high` selects the [upstream template’s default](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/chat_template.jinja) of `0.9`. Both settings can produce private reasoning before the first visible text. The output budget includes those tokens. The one-word test took 50 output tokens on the Spark.

### MacBook Air M4 (32 GB)

`task test-gpu BACKEND=metal` checks a small model with the same three passes, both expert encodings, the sliding cache and DSpark. Full checkpoint measurements here are from the Spark.

## Sampling and reasoning effort

Greedy decoding is the default. Use `-model-sampling` on the CLI or server, or set `Request.ModelSampling` in Go, to use a preset. These values are defined in [sampling.go](sampling.go) for the pinned snapshots. No extra files are needed.

| Model | Temperature | Top p | Top k | Min p | Presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Gemma 4](https://huggingface.co/google/gemma-4-31B-it/blob/main/generation_config.json) | 1 | 0.95 | 64 | 0 | 0 |
| [Qwen4, reasoning off](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) | 0.7 | 0.80 | 20 | 0 | 1.5 |
| [Qwen4, reasoning enabled](https://unsloth.ai/docs/models/qwen4) | 1 | 0.95 | 20 | 0 | 0 |
| [Muse Glimmer, both formats](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/generation_config.json) | 1 | 0.95 | 64 | 0 | 0 |
| [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 1 | 1 | Off | 0.005 | 0 |
| [Inkling-2-Mini](https://unsloth.ai/docs/models/inkling-2-mini) | 1 | 1 | Off | 0 | 0 |

For manual sampling, omit `-model-sampling` and set `-temperature` with optional `-top-p`, `-top-k`, `-min-p` and `-presence-penalty`. The penalty applies once per distinct generated token. `-seed` controls the random draws. A verification step samples from the target distribution in token order.

```sh
task run PROMPT='Explain a B-tree with an example.' -- -mtp -draft-tokens 2 \
  -model-sampling -seed 42 -reasoning-effort low -max-tokens 1024
```

For chat, `-reasoning-effort` or `Request.ReasoningEffort` overrides `-thinking` or `Request.Thinking` (high). The default is `off`. Raw prompts skip the template. Private tokens count toward the output limit.

| Model | Off | Minimal | Low | Medium | High | Xhigh / max |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 instruction models | off | on | on | on | on | on |
| Qwen4 | off | low | low | high | high | xhigh |
| Muse Glimmer | 8, direct reply | 8 | 8 | 32 | 256 | 512 |
| Mistral 5 Nano | low, no forced reasoning prefix | low | low | high | high | max |
| Inkling-2-Mini | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 |

## Speculative decoding

The predictor proposes tokens. The main model checks the block, samples from its own full vocabulary and keeps the matching prefix. At a mismatch it emits its own token and discards the remaining guesses. Accepted tokens and the correction are streamed in order. Only committed positions consume random draws. Small differences in floating-point reductions can change a close decision.

### Qwen4 and Mistral 5 MTP

Add `-mtp` to a GPU run or server command. Both Qwen4 and [Mistral 5](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/MISTRAL5.md) ship their predictor in the target checkpoint. Both default to one guess. Qwen4 also accepts `-draft-tokens 2` or `3`. It feeds the predictor’s four residual streams into the next prediction and restores the recurrent and n-gram history at the accepted token. See [llama.cpp’s Qwen4 predictor](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp#L644-L655). Mistral supports one guess. As in [ds4's Qwen4 proposal policy](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#generation-with-mtp), the predictor can score the first 98,304 vocabulary rows for common text. Two uncommon text tokens in the last 32 restore the full proposal vocabulary.

```sh
# MacBook Air M4
task run PROMPT='Write a bounded LRU cache in Go.' -- -mtp -max-tokens 512
task bench-spec

# DGX Spark
task run MODEL=/data/wingman/models/Qwen4-35B-A3B -- -mtp -draft-tokens 2 -max-tokens 512
task run MODEL=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview BITS=8 CONTEXT=8192 -- -mtp -max-tokens 1024
```

### Inkling DSpark

`-mtp` loads `mtp.safetensors` alongside the target. The [DSpark predictor](https://github.com/vllm-project/vllm/blob/27f0e3bbcb0464a597c5ffed5de6d0d7b803a04d/vllm/models/inkling2/nvidia/dspark.py) mixes features from four target depths, predicts a masked block and conditions each guess on the previous token. Use `-draft-tokens` from 1 to 7. CUDA defaults to one guess, which gave the best throughput on the two Spark prompts. Metal defaults to three. The target verifies the guesses and restores the convolution history at the accepted boundary.

```sh
model=/data/wingman/models/Inkling-2-Mini
task run MODEL="$model" BACKEND=cuda -- -mtp -draft-tokens 1 -max-tokens 1024
task bench-spec MODEL="$model" BACKEND=cuda DRAFT_TOKENS=1
WINGMAN_CUDA_FP16=1 task bench-spec MODEL="$model" BACKEND=cuda DRAFT_TOKENS=1
```

### Muse DFlash-2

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

With `-draft-tree`, the [selector](pkg/model/muse/tree.go) spends the same budget on several possible continuations. This follows the idea in [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/README.md#benchmarks). Each candidate attends to its own ancestors. The target draws one token at a time along the matching branch. Discarded siblings consume no random draws. Only the selected path stays in the live KV cache.

Tree verification requires Muse and its matching assistant. Use FP32 KV for the timings below. Enabling the tree defaults to seven proposals on Metal, 11 on CUDA with INT4 and three on CUDA with NVFP4. Each target call also checks the last emitted token. Short prefixes under 64 tokens and single guesses use a chain. Use `DRAFT_TREE=1` with `task bench-spec`, `task bench-sampled`, `task bench-chat`, `task bench-ds4` or `task test-model`. The model test checks each tree row against a separate pass through its ancestors and tests the next prediction after retaining a branch.

```sh
model=Muse-Glimmer-1.5-30B-INT4
task test-model MODEL="$model" ASSISTANT="$model-assistant" DRAFT_TREE=1
WINGMAN_CUDA_MUSE_INT24=1 task bench-spec BACKEND=cuda MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=11
```

## Model files and quantization

```sh
task download       # resume Qwen4-35B-A3B in the shared model directory
task verify         # check SHA-256 hashes for all pinned files
task inspect        # validate tensor names and shapes, print memory estimates
task demo           # offline Qwen4 smoke test
task test-model     # pinned tokenizer example and a real 4-bit completion
task test-model MTP=1   # check the same reply with the built-in predictor
task test           # Go, portable kernel and Wingman server tests
```

The [download script](scripts/download-model.sh) uses one pinned manifest per repository. For [Qwen4](scripts/qwen4-files.txt) it fetches the 33 source shards, their index, the config, chat template and Qwen’s [compatibility tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat). It resumes partial transfers and skips completed files of the expected size. The engine accepts `tokenizer.json` in the root or under `tokenizer-compat/`. It implements the text chat format directly and never executes downloaded code.

Set `REPO` to download another model. Use `MODEL=alias` to name the snapshot in the shared directory or `MODEL=./destination` to specify an exact path. `task verify` accepts the same arguments.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
```

### Standalone packages

Use `pack` when you want to move or deploy a model without the original shards or the machine’s weight cache. Start from a local floating-point Qwen4 or Gemma 4 snapshot. Ordinary inference still works directly from that snapshot. The following commands plan a conversion, write it once, check it and run it.

```sh
task pack MODEL=Qwen4-35B-A3B EXPERT_GROUP_SIZE=64 -- -profile balanced -table fp8 -dry-run
task pack MODEL=Qwen4-35B-A3B EXPERT_GROUP_SIZE=64 OUTPUT=./models/qwen-small -- -profile balanced -table fp8
task verify MODEL=./models/qwen-small
task run MODEL=./models/qwen-small BACKEND=metal
```

`OUTPUT` is a filesystem path to a new directory. Allow `OutputBytes` free on that volume while keeping the source. The [writer](internal/checkpoint/export.go) streams to a sibling staging directory, checks the result, then renames it into place. It reuses valid local packs on a cache hit. Misses go directly to the output. Use `-cache -` to skip cache reads. No input files are removed. Move the entire directory, including `wingman.json`, `weights-*.wm`, tokenizer, config and other assets. The package keeps vision and optional MTP tensors. Check the model’s terms before distributing it.

`task inspect MODEL=./models/qwen-small` reports the stored layout and decoder size. `task verify` or `wingman inspect -verify` also reads every tensor, including lazy embeddings and optional components. Version 1 checks asset SHA-256 hashes and per-tensor CRC32 for accidental corruption. Use a trusted source for the package itself. The CLI, server and `engine.Open` pick up its precision automatically. Leave weight options unset or at zero. Conflicting overrides fail at open. KV precision remains configurable.

The CLI defaults to `-bits 4`. `engine.Pack(ctx, source, output, engine.PackOptions{Bits: 4})` uses the same setting. Zero in Go preserves source precision. `-expert-bits` and `-expert-group-size` work like the generation options. Add `-revision` to record a source revision. Use `-dry-run` to get the exact planned file size from metadata without writing files. The `auto` profile also runs its calibration during a dry run.

| Packing option | Effect |
| --- | --- |
| `-profile uniform` (default) | Use the requested precision for eligible matrices, preserving small control weights and routers. |
| `-profile balanced` | Qwen4 only. Starting from INT4, promote shared experts, stream mixers and lexical projections to INT8. This adds 158 MB to the target decoder. |
| `-profile auto` | Measure dense INT8 upgrades from an INT4 baseline using representative text and a decoder weight budget. Routed expert precision stays fixed. |
| `-table bf16` (Qwen4 default) | Preserve the original 40.96 GB on-disk lexical table. |
| `-table fp8` | Convert the Qwen4 table to 20.48 GB of E4M3. One streaming pass measures the global scale before writing the package. |
| `-table int4` | Compress the Qwen4 table to 12.80 GB. Each row contains its own INT4 codes and a BF16 scale and offset for every 32 values. |

Only the requested table rows are read during inference. With the balanced example above the package is 62.69 GB with BF16, 42.21 GB with FP8 or 34.53 GB with INT4. The target decoder stays at 20.32 GB. These are lossy conversions. In a test changing only the table on an INT8 decoder with group-64 INT4 experts, FP8 and INT4 each agreed with BF16 on 718 of 768 top choices. Mean KL divergence was 0.020 for FP8 and 0.032 for INT4. This small sample covered code, documentation, JSON and Italian prose. Validate the result on your own prompts before replacing a deployment.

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

Inspired by [Model Optimizer’s budgeted precision search](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html), the [Go search](calibrate.go) compares the last 32 positions of up to 256 raw tokens from the first 64 KiB of UTF-8 text. It measures mean KL divergence from a dense INT8 reference using the same experts and original table. It scores individual groups and checks the proposed combination against the measured alternatives. A smaller KL means closer next-token distributions. Check accuracy on separate prompts. Calibration text is never saved in the package.

`-budget-mib` covers target decoder weights at up to 4,096 tokens. The disk table, vision, predictor, KV and workspace are extra. Calibration needs room for the larger INT8 reference even when the final budget is smaller. `-backend` selects calibration execution only and defaults to CPU. Omit `-dry-run` and specify `-output` to write the selected layout.

### NVIDIA Model Optimizer exports

```sh
task run REPO=nvidia/Gemma-4-26B-A4B-NVFP4 BACKEND=metal
task run REPO=nvidia/Gemma-4-31B-IT-NVFP4 BACKEND=cpu CONTEXT=256
task run REPO=nvidia/Qwen4-35B-A3B-NVFP4 BACKEND=metal EXPERT_CACHE_MIB=4096
```

The three pinned [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) layouts load directly with `BITS=4` or `BITS=0`. Wingman keeps the E2M1 codes, E4M3 scale per 16 values and the global scale of each projection. It uses its own activation and KV math. Gemma’s FP8 KV recipe does not change `KV_BITS`. Expert precision overrides and offline repacking are unavailable for these releases. `StoredWeightBytes` reports the decoder payload. Allow about 17.64 GB for Gemma 26B, 31.48 GB for Gemma 31B or 23.77 GB for Qwen4, plus runtime buffers. Smaller downloads can still need more memory than local affine INT4.

The CPU reads NVIDIA’s routed experts through shared read-only file mappings on supported platforms. The GPU can also stage them on demand. On Metal, the loader reads selected projections directly into shared GPU buffers. On a 32 GB Mac, try `EXPERT_CACHE_MIB=4096` for NVIDIA Qwen4. One routed layer requires just over 432 MiB, so the minimum whole-MiB setting is 433. With `-mtp`, the predictor’s BF16 expert layer stays resident and counts toward the budget, bringing the minimum to 1,969 MiB. This leaves less space for the target experts and can slow generation even at high draft acceptance rates. Offloading is sensitive to SSD speed and page cache state.

### Local weight precision

The following settings use the original Qwen4 source files. For Muse, Mistral and Inkling, `BITS=4` and `BITS=0` keep the shipped weights. Mistral, original Qwen4, Google Gemma 4 and Jina Decision accept `BITS=8`.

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

On first open the [Qwen4 packer](internal/checkpoint/weight.go) converts eligible matrices and expert tensors in bounded chunks. INT4 fits a BF16 scale and offset per group using two least-squares updates. INT8 uses an FP32 scale and offset per 64 values. Small control projections and router weights keep their original precision.

The Go API, CLI, server and benchmark tasks share the [packed weight cache](#shared-model-directory). Writes are atomic. If you have a checkout with an older `.cache/weights` directory, pass `-cache .cache/weights` to keep using it or move its contents to the shared directory when no jobs are packing weights. Cache keys include the resolved absolute path of the source shard. A snapshot reached through a symlink shares the same packed files. If only the old symlink key exists, the loader tries to hard-link it to the resolved key. Large entries are memory-mapped and checked for corruption. The INT4 layout has its own cache key. An upgrade rebuilds the 4-bit files once and leaves existing files in place, so allow about 22 GB of additional space if you already have a 4-bit cache. INT8 files are reusable. Replacing a snapshot while preserving modification times requires a fresh cache directory.

**Qwen4 FP8 on Hugging Face.** [Qwen’s FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/README.md) is a separate download with [60.16 GB of tensor data](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/model.safetensors.index.json). Qwen describes it as a quantized copy of the post-trained model. Wingman supports the original checkpoint, local packages and NVIDIA’s mixed NVFP4 release. `BITS=8` selects integer weights. `-table fp8` affects only the lexical table. The loader cannot open Qwen’s FP8 repository.

We checked 216 [128 × 128 blocks](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json) across the gate, up and down projections of one expert each in layers 0, 19 and 39. Conversion from the original BF16 weights reproduced all 216 scales and all 3,538,944 sampled E4M3 values exactly. This supports direct conversion for those tensors. It cannot establish the full training history. [vLLM’s note on quantization-aware training](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml#L361-L366) concerns the NVFP4 KV cache.

**Expert offloading on Metal and CUDA.** Set `EXPERT_CACHE_MIB` (`-expert-cache-mib` in the CLI or server, `Options.ExpertCacheBytes` in Go) to cap GPU storage for the routed experts of Qwen4 or Gemma 4 MoE. Zero keeps all weights resident. The budget rounds down to whole layers so every expert can participate in one prompt batch. For Qwen4-35B-A3B the minimum is 480 MiB at INT4, 432 MiB at INT4 with groups of 64, or 864 MiB at INT8. An undersized budget fails at open with the required size. Allow additional space for dense weights, shared experts, KV and workspace.

```sh
task server BACKEND=cuda EXPERT_CACHE_MIB=4096
task bench BACKEND=metal EXPERT_CACHE_MIB=1024 PREFILL=128 DECODE=32
```

The [expert cache](internal/gpu/offload.go) keeps source or packed weights on the host. Large matrices can use file mappings so the OS can reclaim cold pages. Disabling the packed weight cache with `-cache -` requires enough host memory for all packed experts. On unified-memory devices, host pages and GPU allocations both use system RAM.

Each router selects the rows to upload. The GPU keeps recently used experts across requests and reuses the same projections for prefill, decode and Qwen4 MTP. Reading the routing decisions back adds latency and disables CUDA Graph replay while offloading. `Engine.ExpertCacheStats()` reports total routed weight bytes, GPU allocation, cumulative uploaded weight bytes and cache hits and misses. Each distinct expert selected in one layer and batch counts once.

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

**KV precision** is independent of the weights. `KV_BITS=8` and `KV_BITS=4` store signed integer codes with one floating-point scale per 32 channels. Recurrent state and the Qwen and Mistral indexers retain their original precision. Muse and Inkling reuse slots for sliding attention. Estimates below cover KV at 4,096 tokens, including scale overhead.

| Model | FP32 (default) | INT8 | INT4 |
| --- | ---: | ---: | ---: |
| Qwen4 | 165 MiB | 50 MiB | 30 MiB |
| Muse, CPU or Metal | 299 MiB | 84.1 MiB | 46.7 MiB |
| Muse, CUDA | 338 MiB | 95.1 MiB | 52.8 MiB |
| Mistral 5 Nano | 80 MiB | 34 MiB | 26 MiB |
| Inkling-2-Mini | 1,216 MiB | 342 MiB | 190 MiB |

`task inspect` estimates the target alone and uses 512 spare sliding rows for Muse. CUDA reserves 1,024 by default. Reducing `WINGMAN_CUDA_BATCH` to 512 gives the CPU and Metal cache sizes in the table. A separate assistant and a [saved window for retries](#prompt-reuse) need additional memory.

For Qwen4 with 4-bit weights, smaller caches traded some agreement for memory. Rates are tokens/s from `task bench-prefill KV_BITS=…` after 2,048 prompt tokens. Agreement and mean KL divergence compare the next 64 teacher-forced predictions against FP32 KV on the same device. Run `task bench-kv PREFILL=2048 DECODE=64` to repeat this sample. Lower KL means a closer probability distribution.

| Device | KV | Prefill 2,048 | Decode at 2,048 | Top token matches | Mean KL (nats) |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | FP32 | 1,907.17 | 41.93 | 64/64 | 0 |
| DGX Spark | INT8 | 1,877.31 | 42.41 | 59/64 | 0.0187 |
| DGX Spark | INT4 | 1,873.77 | 42.08 | 55/64 | 0.0426 |
| MacBook Air M4 | FP32 | 153.59 | 21.30 | 64/64 | 0 |
| MacBook Air M4 | INT8 | 164.46 | 21.00 | 58/64 | 0.0748 |
| MacBook Air M4 | INT4 | 170.22 | 20.16 | 55/64 | 0.0554 |

On the Spark, `task bench-kv MODEL=Inkling-2-Mini PREFILL=2048 DECODE=64` gave 60/64 top-token matches and 0.00152 mean KL for INT8. INT4 gave 59/64 matches and 0.01624 mean KL. These short comparisons measure agreement on one passage.

For text generation the CLI and server binaries default to CPU and 4-bit weights. Pass `-backend metal` to match the Mac tasks. The Go API keeps source precision when `Options.Bits` is zero. Other options include `-raw`, `-context`, `-temperature`, `-seed`, repeatable `-stop` and `-max-tokens` (default 256, or 1,024 for Mistral and high-effort Inkling). Use `-cache -` to turn off disk caching.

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

`task bench` opens the model once and runs the [same text](testdata/bench.txt) twice from position zero. The repeat pass can reuse pages in memory. Both passes rebuild the prompt state. The first open includes any packing, cache validation and Metal shader compilation. The ds4 sweeps and the KV, weight and activation comparisons fetch and verify their prompt file on first use. Set `WM_INPUT` to use a local text file. The model stays open between requests in `task server`.

* **Prefill** measures the time to process the prompt and produce the first logits.
* **Decode** evaluates one known continuation token per step, like [ds4-bench with teacher forcing](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_bench.c#L908-L911). This keeps the length fixed even if a model would stop early. The first step is measured after prefill. Steady throughput excludes that step. Tokenization, sampling and HTTP are outside these timers.
* **Metal** reports average time waiting for n-gram reads, CPU command encoding and GPU execution times per token. The tiled count is the number of dense matrix multiplications run by the SIMD-group kernel. GPU timestamps come from completed command buffers. Scheduling, copies and other overhead can account for the rest of the wall time.

### Current prefill and decode throughput

`task bench-prefill` measures one prompt at a time using a pinned, checksum-verified copy of [*I promessi sposi*](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/speed-bench/promessi_sposi.txt). It warms the longest prompt, starts each trial with an empty KV cache and reports the median of three trials through 512 tokens and two at longer lengths. Each trial includes eight teacher-forced decode steps. The table reports tokens/s with the indicated weights, FP32 KV and a 4,096-token context.

| Device | Checkpoint | Prefill 128 | Prefill 512 | Prefill 2,048 | Decode at 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Gemma 4 26B A4B IT 4-bit | 997.58 | 2,061.98 | 1,860.11 | 37.31 |
| DGX Spark | Gemma 4 31B IT 4-bit | 291.17 | 343.31 | 308.58 | 8.08 |
| DGX Spark | Qwen4 4-bit | 840.24 | 1,646.49 | 1,907.17 | 43.94 |
| DGX Spark | Qwen4 4-bit, expert groups of 64 | 874.42 | 1,693.79 | 1,935.18 | 44.53 |
| DGX Spark | Qwen4 4-bit, FP16 prefill | 960.87 | 1,939.15 | 2,395.77 | 44.71 |
| DGX Spark | Qwen4 4-bit, expert groups of 64, FP16 prefill | 1,006.41 | 2,016.36 | 2,415.34 | 44.22 |
| DGX Spark | Muse INT4, INT24 decode | 607.09 | 907.44 | 959.92 | 12.64 |
| DGX Spark | Muse INT4 | 615.73 | 915.52 | 961.89 | 13.48 |
| DGX Spark | Muse NVFP4, calibrated FP4 MLP | 583.65 | 952.78 | 841.80 | 11.55 |
| DGX Spark | Muse NVFP4, higher-precision activations | 578.00 | 846.97 | 930.35 | 11.17 |
| DGX Spark | Mistral 5 Nano MXFP4 | 547.25 | 1,139.41 | 1,365.11 | 18.69 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | 499.89 | 967.49 | 1,197.49 | 26.31 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, FP16 prefill | 572.88 | 1,219.44 | 1,638.30 | 26.28 |
| DGX Spark | Inkling-2-Mini | 558.86 | 1,300.52 | 1,466.00 | 27.26 |
| DGX Spark | Inkling-2-Mini, FP16 prefill | 568.32 | 1,348.52 | 1,722.58 | 27.14 |
| DGX Spark | Inkling-2-Mini, NVFP4 / MXFP8 inputs | 557.84 | 1,341.10 | 1,636.18 | 27.39 |
| DGX Spark | Inkling-2-Mini, FP16 + NVFP4 / MXFP8 | 564.91 | 1,398.82 | 1,961.58 | 27.32 |
| MacBook Pro M4 Max | Qwen4 4-bit | 796.94 | 1,268.93 | 1,107.66 | 60.89 |
| MacBook Air M4 | Qwen4 4-bit | 142.51 | 186.36 | 153.59 | 24.66 |
| MacBook Air M4 | Qwen4 4-bit, expert groups of 64 | 262.10 | 284.16 | 221.81 | 26.43 |
| MacBook Air M4 | Qwen4 8-bit, 4-bit experts | 160.78 | 178.81 | 179.97 | 18.03 |
| MacBook Air M4 | Muse INT4 | 32.43 | 36.06 | 34.79 | 6.30 |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | 33.23 | 32.56 | 32.01 | 3.66 |

The MacBook Air is fanless. We ran the 64-value groups first and the standard Qwen4 groups second. These short runs are sensitive to temperature and memory pressure, so the difference includes run-to-run variation. For chat, measure time to first text with [prompt reuse](#prompt-reuse) as well.

```sh
# DGX Spark, after the environment setup above
task bench-prefill MODEL=/data/wingman/models/Qwen4-35B-A3B
task bench-prefill MODEL=/data/wingman/models/Inkling-2-Mini
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=Inkling-2-Mini
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=Inkling-2-Mini
task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-prefill MODEL=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_FP4=1 task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
task bench-prefill MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-prefill MODEL="$model"
task bench-prefill MODEL="$model" BITS=8
WINGMAN_CUDA_FP16=1 task bench-prefill MODEL="$model" BITS=8

# MacBook Pro M4 Max and MacBook Air M4
task bench-prefill

# Additional MacBook Air M4 runs
task bench-prefill EXPERT_GROUP_SIZE=64
task bench-prefill BITS=8 EXPERT_BITS=4
task bench-prefill REPO=meta-models/Muse-Glimmer-1.5-30B-INT4
task bench-prefill REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### Qwen4 weight precision on the DGX Spark

The same snapshot supports several memory and speed trade-offs. The table combines the warm prefill sweep above with `task bench-weights PREFILL=2048 DECODE=256`. That test scores the next 256 known tokens after the first 2,048, using FP32 KV for every run. Agreement counts how often the most likely token matches the source model. KL measures the difference between the full next-token distributions, in nats. This is a single passage, so the figures say little about accuracy on other tasks.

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

On CUDA, `WINGMAN_CUDA_FP16=1` uses FP16 operands in packed Qwen4 projections for wide prefill batches of at least 48 tokens. It also enables [fused attention](internal/kernels/attention/flash.cuh) from 32 tokens per batch. Both paths require FP32 KV. Accumulation stays in FP32. It reuses the same weight cache. The default uses two BF16 planes for these projections. FP16 can change the generated text, including when decoding greedily. For this passage, `BITS=8 EXPERT_BITS=4` with FP16 prefill balanced speed and agreement on the Spark.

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

### Mistral 5 weight precision on the DGX Spark

`BITS=8` keeps the routed experts in MXFP4. For longer inputs, add `WINGMAN_CUDA_FP16=1` to use FP16 operands for wide INT8 projections and fused attention during prefill, with FP32 accumulation. The [throughput table](#current-prefill-and-decode-throughput) reports both modes.

On the same 256-token passage as Qwen4, INT8 matched the original checkpoint's top choice 245 times with mean KL of 0.0033 nats. With FP16 prefill it matched 247 times with mean KL of 0.0034 nats.

```sh
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
WINGMAN_CUDA_FP16=1 task bench-weights MODEL="$model" PREFILL=2048 DECODE=256
```

### CUDA activation precision

`task bench-activations` holds each checkpoint, its weight packing and FP32 KV fixed on the Spark. After 2,048 prompt tokens, it compares 64 next-token distributions using the same continuation from *I promessi sposi*. Top-1 counts how often both modes picked the same token. Mean KL measures how much the distribution changed from the default. Both KL and mean next-token loss are in nats. This short passage checks numerical changes within a model. It cannot establish overall model quality.

| Checkpoint | CUDA mode | Top-1 | Mean KL | Default loss | Selected loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 4-bit | FP16 prefill | 59/64 | 0.027081 | 2.972590 | 2.983910 |
| Mistral 5 Nano INT8 / MXFP4 | FP16 prefill | 63/64 | 0.000640 | 2.854436 | 2.855429 |
| Muse INT4 | INT24 decode | 64/64 | <0.000001 | 2.707995 | 2.707995 |
| Muse NVFP4 | Calibrated FP4 MLP | 61/64 | 0.033544 | 2.673638 | 2.686174 |
| Inkling-2-Mini | FP16 prefill | 62/64 | 0.000701 | 2.645661 | 2.653643 |
| Inkling-2-Mini | NVFP4 / MXFP8 | 62/64 | 0.003685 | 2.645661 | 2.657615 |
| Inkling-2-Mini | FP16 + NVFP4 / MXFP8 | 60/64 | 0.003052 | 2.645661 | 2.632119 |

For Muse INT4, `WINGMAN_CUDA_MUSE_INT24=1` enables [integer tensor-core projections](internal/kernels/projection/muse_int24.cuh) for decode and verification on SM80 and newer. Each group of 256 activations gets one scale. Three INT8 products reconstruct the signed 24-bit dot product with FP32 accumulation. This keeps the downloaded INT4 weights, their scales and offsets, and the large prompt kernels unchanged. Rounding can still change an answer. Compare ordinary and assisted decoding with the same setting.

Run with `CUDA_ARCH=sm_121a` on the Spark. The task tries the applicable modes automatically. Use `PREFILL`, `DECODE` and `WM_INPUT` to change the lengths or supply your own text.

```sh
task bench-activations
task bench-activations MODEL=NemoChonk-Nano-95B-A7B-Preview BITS=8
task bench-activations MODEL=Muse-Glimmer-1.5-30B-INT4
task bench-activations MODEL=Muse-Glimmer-1.5-30B-NVFP4
task bench-activations MODEL=Inkling-2-Mini
```

### Speculative decoding measurements

`task bench-spec` measures end-to-end generation in a warm engine with an empty prompt cache. It includes prompt rendering, prefill, drafting, verification and streaming. Loading is excluded. Each prompt has a 96-token greedy budget. The benchmark checks all sampled token IDs, including private tokens, along with completion text and finish reasons.

Each cell gives assisted output tokens/s, the median of three trials. A multiplier above 1× means speculation was faster than ordinary decoding. The fraction counts accepted proposals out of all proposals checked. Both prompts generated 96 identical tokens with and without speculation. The Go prompt asks for an LRU cache and a unit test.

| Device | Checkpoint | Method | B-tree tokens/s | Accepted | Go tokens/s | Accepted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Qwen4 4-bit | MTP, 1 guess | 52.10 (1.21×) | 38/57 | 58.14 (1.37×) | 45/49 |
| DGX Spark | Qwen4 4-bit | MTP, 2 guesses | 54.64 (1.26×) | 49/91 | 67.04 (1.57×) | 59/72 |
| DGX Spark | Qwen4 4-bit | MTP, 3 guesses | 51.02 (1.18×) | 51/130 | 66.50 (1.56×) | 63/95 |
| DGX Spark | Qwen4 8-bit, 4-bit experts | MTP | 45.28 (1.27×) | 38/56 | 49.17 (1.39×) | 44/51 |
| DGX Spark | Qwen4 source, 4-bit experts | MTP | 38.23 (1.36×) | 41/53 | 40.77 (1.47×) | 45/49 |
| DGX Spark | Qwen4 8-bit | MTP | 39.94 (1.25×) | 38/56 | 41.60 (1.31×) | 41/53 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2, 7 guesses | 17.70 (1.37×) | 47/323 | 32.70 (2.54×) | 70/163 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2, 15 guesses | 17.55 (1.36×) | 48/647 | 32.03 (2.49×) | 70/331 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 11 proposals | 23.01 (1.79×) | 59/366 | 38.22 (2.97×) | 74/203 |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 15 proposals | 23.13 (1.79×) | 60/471 | 37.42 (2.91×) | 74/270 |
| DGX Spark | Muse INT4 | DFlash-2 | 20.35 (1.49×) | 48/137 | 29.11 (2.13×) | 63/92 |
| DGX Spark | Muse NVFP4, calibrated FP4 MLP | DFlash-2 | 19.84 (1.72×) | 53/123 | 26.24 (2.27×) | 64/92 |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 | 17.68 (1.57×) | 52/125 | 21.28 (1.89×) | 60/102 |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 tree, 3 proposals | 18.07 (1.60×) | 53/122 | 21.45 (1.90×) | 60/102 |
| DGX Spark | Mistral 5 Nano MXFP4 | MTP | 21.49 (1.18×) | 33/61 | 21.24 (1.18×) | 32/62 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | MTP | 28.21 (1.12×) | 33/61 | 27.86 (1.12×) | 32/62 |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4, FP16 prefill | MTP | 28.33 (1.12×) | 33/61 | 27.88 (1.12×) | 32/62 |
| DGX Spark | Inkling-2-Mini | DSpark, 1 guess | 30.33 (1.10×) | 35/59 | 31.07 (1.14×) | 37/57 |
| DGX Spark | Inkling-2-Mini, FP16 prefill | DSpark, 1 guess | 30.34 (1.10×) | 35/59 | 31.17 (1.14×) | 38/57 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 1 guess | 28.18 (1.08×) | 38/57 | 31.89 (1.27×) | 45/49 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 2 guesses | 27.25 (1.13×) | 49/91 | 33.95 (1.42×) | 59/72 |
| MacBook Air M4 | Qwen4 4-bit | MTP, 3 guesses | 18.43 (0.71×) | 51/130 | 25.75 (1.19×) | 63/95 |
| MacBook Air M4 | Qwen4 8-bit, 4-bit experts | MTP | 19.62 (1.17×) | 38/56 | 20.98 (1.27×) | 44/51 |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 7 proposals | 4.05 (1.08×) | 58/246 | 5.71 (1.54×) | 72/149 |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 15 proposals | 3.57 (0.82×) | 60/471 | 4.94 (1.15×) | 74/270 |
| MacBook Air M4 | Muse INT4 | DFlash-2, 7 guesses | 2.61 (0.75×) | 47/323 | 4.89 (1.49×) | 70/163 |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | DFlash-2 | 3.05 (1.19×) | 54/271 | 4.30 (1.66×) | 70/164 |

The seven-candidate Muse INT4 tree on the M4 improved both prompts. Its chain of seven guesses helped the Go task and slowed the B-tree explanation. A wider tree reduced checks from 22 to 20 on Go but took longer per check. For Qwen4 at 4 bits on the M4, one guess was fastest on the B-tree prompt and two on the Go prompt. Ordinary rates vary across runs on the fanless Air. On the Spark, two Qwen4 guesses worked well for both prompts. The Inkling chat prompts used 36 and 41 tokens, below the 512-token threshold for packing expert inputs. The [longer prompts](#longer-contexts) show how the result changes with context length.

Use `MODEL` to select a target. For Muse, `ASSISTANT` defaults to `<MODEL>-assistant`. Override `DRAFT_TOKENS`, `CONTEXT`, `GENERATE`, `RUNS` or the environment variable `WM_SPEC_PROMPT` to measure another workload. The `input` column includes the chat template. For `task test-model` and `task bench-chat`, opt into speculation explicitly with `MTP=1` or `ASSISTANT=/path/to/assistant`.

```sh
# DGX Spark
model=/data/wingman/models/Qwen4-35B-A3B
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" DRAFT_TOKENS=2
task bench-spec MODEL="$model" DRAFT_TOKENS=3
task bench-spec MODEL="$model" BITS=8 EXPERT_BITS=4
task bench-spec MODEL="$model" BITS=0 EXPERT_BITS=4
task bench-spec MODEL="$model" BITS=8
model=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4
task bench-spec MODEL="$model"
WINGMAN_CUDA_MUSE_INT24=1 task bench-spec MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=11
model=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
WINGMAN_CUDA_FP4=1 task bench-spec MODEL="$model"
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" DRAFT_TREE=1 DRAFT_TOKENS=3
model=/data/wingman/models/NemoChonk-Nano-95B-A7B-Preview
task bench-spec MODEL="$model"
task bench-spec MODEL="$model" BITS=8
WINGMAN_CUDA_FP16=1 task bench-spec MODEL="$model" BITS=8

# MacBook Air M4
task bench-spec
task bench-spec DRAFT_TOKENS=2
task bench-spec DRAFT_TOKENS=3
task bench-spec BITS=8 EXPERT_BITS=4
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-INT4
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-INT4 DRAFT_TREE=1 DRAFT_TOKENS=7
task bench-spec REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### Sampled generation

`task bench-sampled` reports time to the first sampled token, including private reasoning. The generation rate divides all subsequent tokens by their combined generation time. It excludes loading, warmup and prompt processing. Each trial starts with an empty prompt cache. The token checksum includes the first token and lets you spot differences across runs. For exact greedy comparisons use `task bench-spec`.

Set `RETRY=1` to repeat each request with the same seed and a warm cache. The benchmark reports the reused prompt length and time to the first sampled token. It checks every generated token ID and the finish reason against the first run. Retry timings stay out of the pooled rate.

On a DGX Spark we used Muse INT4 with INT24 decode, DFlash-2, FP32 KV and a 131,072-token context. Each setting generated up to 700 tokens per answer with temperature 1, top-p 0.95 and top-k 64. The rates below are tokens/s. The long input contained 25,389 tokens.

| Draft strategy | Write code | Edit code | Explain code | Long context | All 27 answers | Tokens per step | ms per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain, 7 guesses | 41.28 | 56.28 | 29.21 | 19.33 | 27.69 | 3.33 | 120.44 |
| Tree, 11 proposals | 48.80 | 72.44 | 34.31 | 21.88 | 32.38 | 4.03 | 124.51 |
| Tree, 15 proposals | 52.28 | 79.27 | 34.96 | 20.99 | 33.11 | 4.34 | 131.18 |

All 27 output lengths and token checksums matched across strategies. The pooled rate covers 16,905 tokens after the first token of each answer. The [upstream results](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/README.md#benchmarks) use an RTX 3090, a GGUF checkpoint and an 8-bit KV cache. The hardware and execution settings differ.

To repeat [glimmer-turbo’s nine prompts](https://github.com/NevermindNilas/glimmer-turbo/blob/3e5dfe8808c09177b22c5d15e392531f2af3c576/bench/bench.py), run the following on the Spark. The [prompt builder](scripts/glimmer-prompts.go) verifies three pinned files and uses Git to apply only the patch for the source file in the long prompt. It does not execute the downloaded code or require Python, llama.cpp binaries or a GGUF model.

```sh
task glimmer-prompts
model=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-sampled BACKEND=cuda MODEL="$model" \
  ASSISTANT="$model-assistant" DRAFT_TREE=1 DRAFT_TOKENS=11 \
  PROMPTS=.cache/glimmer-turbo.json RUNS=3 GENERATE=700 CONTEXT=131072
```

Use `PROMPT` for one question or `PROMPTS` for a local JSON array such as `[{"name":"review","text":"Review this Go function for edge cases. func last(s []int) int { return s[len(s)-1] }"}]`. Each entry is a user message. The benchmark uses the model sampling settings and seeds 1 through `RUNS`.

### Longer contexts

`task bench-ds4` follows the [ds4 Qwen4 protocol](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#measure-throughput) with 96 greedy decode steps, EOS excluded. The default lengths use a context limit of 16,480 tokens. Prompt chunk size can vary with device, position and available workspace. Rounding differences can change a close next-token choice, particularly on long inputs. Keep the batch settings fixed when comparing runs.

Each cell gives **prefill / decode tokens per second**. MTP decode time includes building the predictor cache for the prompt. For a fresh long prompt and a short reply on the M4 Air, ordinary decoding can finish sooner.

#### Qwen4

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

#### Muse Glimmer

All rows use the INT4 checkpoint, FP32 KV and 1,024-token prompt batches on the Spark. The tree uses the paired INT4 assistant. DFlash-2 throughput varies with the predictability of the continuation. At 16,384 tokens, the first and last greedy token IDs matched across all settings.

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

#### Mistral 5 Nano

The [sparse indexer](internal/kernels/attention/selector.cuh) retains all causal keys in memory and selects 2,048 per query. On Spark, the optimized implementation matched the reference selector’s top token on 32 teacher-forced predictions at prompt lengths from 2,045 to 8,192. The two computations use different reduction orders, so their logits can differ slightly.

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

#### Inkling-2-Mini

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

### Incremental prefill

`task bench-intervals` follows the [incremental context sweep](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/PERFORMANCE.md). It retains the previous prompt, measures only newly appended input, probes 128 greedy tokens, then restores recurrent state and KV before the next interval. The published DeepSeek results use a different model.

Each cell gives **appended prompt / decode tokens per second** for the last 2,048 input tokens at each context length.

| Device and model | 2,048 | 4,096 | 6,144 | 8,192 |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark, Qwen4 4-bit | 1,859.87 / 42.45 | 1,700.28 / 42.09 | 1,563.76 / 41.25 | 1,597.74 / 40.16 |
| DGX Spark, Inkling-2-Mini | 1,450.41 / 25.31 | 1,255.85 / 24.29 | 1,064.69 / 23.36 | 995.23 / 22.58 |
| DGX Spark, Inkling-2-Mini, FP16 prefill | 1,708.39 / 25.24 | 1,654.61 / 24.23 | 1,614.09 / 23.31 | 1,576.01 / 22.52 |
| DGX Spark, Inkling-2-Mini, FP16 + NVFP4 / MXFP8 | 1,930.23 / 25.33 | 1,858.48 / 24.34 | 1,821.10 / 23.44 | 1,770.36 / 22.62 |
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

#### Filling a 128K window

The [coding exchange](#coding-agent-measurements) uses about 17K–22K input tokens. Here we filled **all 131,072 positions** with the public *I promessi sposi* benchmark. We appended 16,384, 16,384, 32,768 and 65,408 input tokens in sequence. Each pair gives **appended input / greedy decode tokens per second**. The final probe starts at 130,944 and generates 128 tokens. Each row is one run with the model already loaded. This checks throughput and context capacity. It does not measure retrieval accuracy.

| DGX Spark model and decoding | 16,384 | 32,768 | 65,536 | 130,944 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 INT4, ordinary | 2,160.43 / 36.71 | 2,008.28 / 28.73 | 1,812.86 / 21.37 | 1,473.06 / 13.93 |
| Qwen4 INT4, MTP 2 | 2,158.60 / 32.21 | 2,007.62 / 24.69 | 1,812.89 / 20.23 | 1,475.77 / 9.35 |
| Mistral 5 Nano INT8 / MXFP4, ordinary | 1,477.22 / 25.09 | 1,270.31 / 24.52 | 1,030.57 / 23.81 | 747.19 / 22.55 |
| Mistral 5 Nano INT8 / MXFP4, MTP 1 | 1,473.65 / 25.80 | 1,269.72 / 23.59 | 1,030.74 / 23.10 | 742.58 / 18.53 |
| Inkling-2-Mini, ordinary | 1,756.00 / 19.58 | 1,426.10 / 15.13 | 1,020.50 / 9.66 | 683.05 / 5.74 |
| Inkling-2-Mini, DSpark 1 | 1,744.30 / 17.42 | 1,407.81 / 12.71 | 1,014.36 / 7.90 | 681.00 / 4.43 |
| Muse INT4, INT24 decode, ordinary | 948.68 / 10.40 | 861.89 / 8.60 | 770.83 / 6.17 | 639.77 / 3.75 |
| Muse INT4, INT24 decode, DFlash-2 tree 11 | 923.31 / 24.57 | 841.72 / 10.70 | 755.14 / 6.03 | 629.36 / 2.91 |

All runs used FP32 KV. Qwen4, Mistral and Inkling used FP16 prefill. Inkling also used packed NVFP4 / MXFP8 expert inputs. Decode time includes setting up predictor history for newly appended input when required. These probes add tens of thousands of tokens before a short reply. In a chat, a tool result may add only a few hundred tokens.

At the last interval Qwen4 led on prefill, and Mistral led on decode. Ordinary decoding was faster than speculation for all four 128-token replies there. With Muse at 16K, DFlash-2 more than doubled decode throughput. Choose settings for the expected conversation length and reply size.

To repeat the ordinary runs, omit `MTP`, `ASSISTANT`, `DRAFT_TREE` and `DRAFT_TOKENS` from these commands. Keep the CUDA settings unchanged.

```sh
lengths=16384,32768,65536,130944
WINGMAN_CUDA_FP16=1 task bench-intervals MODEL=Qwen4-35B-A3B BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=2
name=Muse-Glimmer-1.5-30B-INT4
WINGMAN_CUDA_MUSE_INT24=1 task bench-intervals MODEL="$name" BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 ASSISTANT="$name-assistant" DRAFT_TREE=1 DRAFT_TOKENS=11
WINGMAN_CUDA_FP16=1 task bench-intervals MODEL=NemoChonk-Nano-95B-A7B-Preview BACKEND=cuda \
  BITS=8 LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=1
WINGMAN_CUDA_FP16=1 WINGMAN_CUDA_FP4=1 task bench-intervals MODEL=Inkling-2-Mini BACKEND=cuda \
  LENGTHS="$lengths" CONTEXT=131072 MTP=1 DRAFT_TOKENS=1
```

#### Qwen4 prefill with packed KV on the Spark

The earlier CUDA implementation scored every visible key with INT8 or INT4 KV and masked out unselected blocks afterward. The first [compact kernels](internal/kernels/attention/compact.cuh) read just the selected keys and values for eligible Qwen4 prompt batches. At 128K, changing this path increased INT8 KV prefill throughput by **6.30×** with the same weights and cache precision. The [newer measurements](#sparse-attention-on-both-gpus) include compact decode and verification.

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
# Run from the Spark checkout with the environment above.
task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=8 CONTEXT=131072 LENGTHS=130944
task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=32 CONTEXT=131072 LENGTHS=130944
WINGMAN_CUDA_FP16=1 task bench-intervals BACKEND=cuda EXPERT_GROUP_SIZE=64 KV_BITS=32 CONTEXT=131072 LENGTHS=130944
```

### Sparse attention on both GPUs

The Spark's biggest gain in **decode** came from carrying an ordered list of selected blocks all the way through softmax and value mixing. A 128K Qwen4 step visits 2,048 selected keys and at most three keys from the unfinished block. The old decode step still traversed the full history. For **prefill**, computing the selection scores on Tensor Cores made the largest difference with FP32 KV. The [selector](internal/kernels/attention/index.cuh) recomputes near-cutoff scores with the original FP32 reduction before resolving ties.

The same 130,944-token input and 128 greedy steps as above ran once per configuration. Qwen4 used INT4 with 64-value expert groups. Mistral used INT8 dense weights and the original MXFP4 experts. We set `WINGMAN_CUDA_FP16=1` on the Spark. The FP16 projections and fused attention require FP32 KV. The table isolates two changes. The additional measurements below include later kernel tuning. All rates are in tokens/s.

| Spark model and KV | Prefill at `1a07148` | With ordered block list | With matrix scoring | Decode at `1a07148` | Decode with both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 FP32 | 1,678 | 1,716 | 2,095 | 14.17 | 39.04 |
| Qwen4 INT8 | 1,164 | 1,350 | 1,563 | 13.12 | 39.48 |
| Qwen4 INT4 | 1,165 | 1,342 | 1,564 | 13.07 | 40.28 |
| Mistral 5 Nano FP32 | 910 | Already indexed by position | 1,136 | 23.10 | 22.91 |

Splitting the [Qwen4 residual update](internal/kernels/residual/streams.cuh) across four thread blocks for short batches raised FP32 KV decode further to **43.89 tokens/s** at 128K. Prefill was 2,096 tokens/s. At 16K, two runs with the separate decode kernel measured 47.27 and 47.88 tokens/s with a 43.57 tokens/s control between them.

At 256K, the index keys can outgrow the Spark's L2 cache. Scheduling adjacent queries to share each tile of 64 keys reduced GPU time in the index matrix kernel from 14.98 to 5.20 seconds across 1,270 launches in two Nsight Systems profiles. With FP32 KV, overall prefill rose from 1,617 to 1,702 tokens/s for 262,016 input tokens. Decode measured 40.48 and 40.11 tokens/s.

Within each comparison, hashes of the first and last logit vectors and all 128 generated token IDs matched across builds. Set `WM_BENCH_HASHES=1` with `task bench-intervals` to print those checks for greedy decoding without a draft model. This checks one passage per configuration. Changing weights, KV precision or activation rounding can change the answer.

On the **M4 Max**, two separate full Qwen4 runs with INT8 KV measured 664 and 650 prefill tokens/s, in that order. To control for sustained load, we also replayed 80 identical 512-token batches between 8K and 128K, restoring recurrent state and alternating which path ran first. The sum of those batch times fell from 58.24 to 56.27 seconds with matrix scoring. All 80 logit vectors matched. The paired result measures only the sampled batches.

A second paired test kept matrix scoring enabled and varied the other Metal kernels. The faster path uses smaller tiles for narrow projections, reuses each value across eight heads, transposes the attention score product and loads expert inputs ahead of the weights. Over 50 batches of 512 tokens starting at positions 8,192 through 33,280, the sum fell from 32.01 to 29.80 seconds (**7.4% higher throughput**). All 50 output logit vectors matched.

At `0748d89`, the same **130,944 + 128** test with **INT8 KV** measured **1,678 prefill and 43.55 decode tokens/s on the Spark**, and **698 and 40.94 on the M4 Max**. Both matched their own `1a07148` logit and token checks. The Max control measured 46.47 decode tokens/s. Single runs on the Max varied with sustained load.

Mistral on Metal also benefited from reusing each selected key and value across eight query heads. At 16,384 prompt tokens and 32 greedy steps, prefill went from 226 to 327 tokens/s and decode from 24.02 to 28.61. The same output checks passed.

#### Reducing work before the first tool call

Only the final prompt batch needs logits. The [GPU runner](internal/gpu/executor.go) now ends earlier batches at the last operation that changes the model's history. The [graph](internal/graph/cache.go) keeps keys, values and recurrent state. It can skip an assistant's ring buffer only when later rows in the same pass will overwrite every slot before the next proposal. This extends [Basalt’s Muse optimization](https://github.com/jesdga95/basalt/pull/3687) to other model graphs. Verification and draft generation still run in full.

Qwen4 and Mistral skip index queries while all keys fit in the attention budget. They still produce the keys for later rows, following [ds4’s dense prefix change](https://github.com/antirez/ds4/pull/1468). Both backends also process independent groups in Qwen4's [pooling](internal/kernels/attention/pool.inc) and [lexical convolution](internal/kernels/convolution/causal.inc) in parallel.

On Metal, [packed attention](internal/kernels/attention/prefill.metal) reuses scales and codes across key fragments. The [recurrent kernel](internal/kernels/recurrent/delta.metal) advances two state columns together. The mixer combines four residual streams while the projection results are still in threadgroup memory.

Muse Glimmer's Metal prompt kernels share a 128-token projection tile for INT4 and NVFP4. For long attention rows, 512 threads compute exponentials while the original 32 lanes sum them in order. The value kernel splits the 128 channels between SIMD groups. Both full prompts and slices use these kernels when the buffer layout permits.

Muse’s feed-forward layers use the same input for two large projections. Metal computes corresponding gate and up rows together and passes the activated values directly to the down projection. CUDA combines gating and input packing when the down projection uses FP16. Both round after the FP32 gate calculation. Calibrated CUDA FP4 projections keep their own input scaling.

Both [Metal](internal/kernels/attention/selector.metal) and [CUDA](internal/kernels/attention/index.cuh) group the four indexer heads for each query in one lane. This avoids exchanging partial sums across lanes. We tested [Basalt’s distributed reduction](https://github.com/jesdga95/basalt/pull/3688) and then adapted its [Mistral scoring layout](https://github.com/jesdga95/basalt/pull/3373) to Wingman's own matrix formats.

On the Spark, the selector reuses exact scores near the cutoff and falls back to a full selection pass for wide ties. [Compact softmax](internal/kernels/attention/softmax.cuh) uses warp ballots to find each lane's values in the original summation order. [Grouped INT4 experts](internal/kernels/experts/tensor.cuh) share input tiles across warps. Large Qwen4 batches also compute the next four gates while the normalized residual is still in shared memory.

Mistral 5 Nano uses three residual streams. [CUDA](internal/kernels/residual/mistral.cuh) can update them, combine them for the next reader and normalize the result in one kernel. The updated streams remain available to a second reader with different gains. On Metal, the [recurrent kernel](internal/kernels/recurrent/delta.metal) processes two columns together through each of the three ordered updates.

**Fixed input.** We filled each window with one prompt from *I promessi sposi* and 128 greedy decode steps. Rates are tokens/s. We compared `0748d89` with `9c329ef` at the same precision. Qwen4 used INT4 weights with 64-value expert groups. Mistral used INT8 dense weights and MXFP4 experts. The Spark used `WINGMAN_CUDA_FP16=1` except for the default Qwen4 FP32 run. With INT4 or INT8 KV, the engine keeps the higher-precision path for affine projections.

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
| Spark Mistral 5 Nano, FP32 / FP16 prefill | 130,944 | 1,338.58 | 1,463.88 | +9.4% | 22.73 | 22.93 |

Each row is a single comparison. Within each pair, the first and last logit vectors and all 128 greedy token IDs matched byte for byte. To repeat the check, set `WM_BENCH_HASHES=1` for the [Metal](#full-window-test-on-metal) or [CUDA](#qwen4-prefill-with-packed-kv-on-the-spark) commands. Compare hashes across builds at the same precision and batch size.

**Alternating builds.** To control for sustained load on the Mac, we also compared both builds on the same [257,047-token coding prompt](#128k-and-256k-coding-on-the-m4-max-and-spark). Each build kept its own history and processed one section at a time, alternating which build went first. Both used INT8 KV. We compared the full logits after 31 sections of 8,192 tokens and a final 3,095 tokens. All 32 comparisons matched on each device. Times cover only prefill. The HTTP replay below runs the prompt continuously and also generates the tool call.

| Device | Prefill at `0748d89` | Updated prefill | Throughput gain | Faster sections |
| --- | ---: | ---: | ---: | ---: |
| M4 Max | 356.70 s | 326.34 s | +9.3% | 31/32 |
| Spark | 166.46 s | 136.32 s | +22.1% | 32/32 |

An earlier Metal test isolated packed attention, recurrence, pooling, convolution and the mixer before the index scoring change. Restoring the same state and rotating the run order over 24 sections of 2,048 tokens reduced total time from 59.64 to 54.77 seconds. All 24 output vectors matched.

#### Model startup

The [GPU loader](internal/gpu/weights.go) checks the CRC32 of up to eight large cached matrices while it uploads earlier weights. A missing or invalid pack goes through the usual load and conversion path. [Mistral's loader](internal/checkpoint/mxfp4.go) reads each expert matrix and its scales together, with up to eight readers filling separate regions of the final buffer. Metal writes directly to shared storage. CUDA reuses a host buffer across packed matrices once each upload completes.

| Device | Model | Prior open | Open | Less time |
| --- | --- | ---: | ---: | ---: |
| M4 Max | Qwen4 | 3.04 s | 1.15 s | 62.2% |
| M4 Max | Mistral 5 Nano | 13.56 s | 6.12 s | 54.9% |
| Spark | Qwen4 | 3.28 s | 2.44 s | 25.5% |
| Spark | Mistral 5 Nano | 25.57 s | 12.56 s | 50.9% |
| Spark | Muse INT4 | 3.59 s | 2.69 s | 25.0% |
| Spark | Muse NVFP4 | 3.64 s | 2.78 s | 23.8% |
| Spark | Inkling-2-Mini | 4.81 s | 3.98 s | 17.2% |

Each row compares median `engine.Open` time in three fresh processes per loader, using the same inference code, a 131,072-token window and FP32 KV. We ran one warmup before each set of six measured opens, kept existing packs and left the OS file cache enabled. Storage and file cache state matter. For example, the first Mistral open with the prior loader on the Spark took 41.74 seconds. In each comparison the first and last logits and all 16 greedy tokens after a 2,048-token prompt matched exactly. A running server keeps the weights resident.

### Kernel references

[Basalt's Qwen4 scorer](https://github.com/jesdga95/basalt/blob/2c7ec421621d7cac0ca11a2e5af447ac2e8103d9/src/models/qwen4exp/kernels/qsa_select_scores.cuh) and [two-pass selection](https://github.com/jesdga95/basalt/blob/2c7ec421621d7cac0ca11a2e5af447ac2e8103d9/src/models/qwen4exp/kernels/qsa_select_two_pass.cuh) informed the sparse attention work. Wingman keeps its own weight layout, rechecks candidates near the selection boundary in FP32 and uses separate [projection](internal/kernels/projection/dispatch.cuh), [expert](internal/kernels/experts/dispatch.cuh) and [attention](internal/kernels/attention/dispatch.cuh) paths. The measurements here run Wingman. No Basalt build or model conversion is required.

The CUDA kernels use [grouped experts](internal/kernels/experts/tensor.cuh), [tiled attention](internal/kernels/attention/prefill.cuh) and [recurrent scans](internal/kernels/recurrent/delta.cuh). Useful references include [ds4's Qwen4 implementation](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_qwen4_cuda.cuh) and [llama.cpp's quantized matrix multiplication](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-cuda/mmq.cuh). The Metal paths use SIMD-group matrix operations and compact routed tokens into tiles, informed by [ds4's routed projections](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/metal/mistral5.metal) and llama.cpp’s [large](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-metal/kernels/mul_mm.metal) and [small](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-metal/kernels/mul_mv_mma.metal) Metal projections. Neither project is a runtime dependency.

### Comparing Qwen4 on Metal

| Stage | Wingman | [ds4 at dd23541](https://github.com/antirez/ds4/tree/dd23541a2df726dae82fbba1cbb4fb233a6e5f02) |
| --- | --- | --- |
| Open | Validates the packed cache with CRC32 and starts bringing mapped weights into GPU memory during loading | [Maps a GGUF](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L3378-L3408) with optional page warming |
| Prompt | [Layer-major prompts](internal/gpu/metal_darwin.m), [tiled projections](internal/kernels/projection/prefill.metal), [sparse attention](internal/kernels/attention/prefill.metal), and [grouped experts](internal/kernels/experts/route.metal) | [Groups tokens by expert and uses tiled matrix multiplication for large batches](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L62846-L62930) |
| Decode | [Vectorized projections](internal/kernels/projection/dense.inc) and [parallel top-k selection](internal/kernels/attention/select.inc) | [Fused mixing and parallel routing](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/metal/qwen4.metal#L1217-L1248) |
| N-grams | [16 rows per token, eight readers for decode and up to 128 for prefill, overlapped with the previous GPU batch](pkg/model/qwen/ngram.go) | [Sorts row requests and overlaps reads](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L61640-L61692) |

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

## Native backends

Models choose operations and supply their parameters. The [CPU](internal/cpu) and [GPU](internal/gpu) packages manage execution, caches and device buffers. Implementations of an operation live together under [internal/kernels](internal/kernels/README.md). For example, [grouped attention](internal/kernels/attention) serves text, vision, speech and diffusion.

`task gpu` and `task gpu-server` use cgo for GPU inference. On macOS the bridge calls the Objective-C Metal host. On Linux it calls the CUDA library built by `nvcc`. The CPU engine works with `CGO_ENABLED=0`. `task cli` and `task build-server` use that setting to build CPU-only binaries. Explicit GPU requests fail if the device is unavailable.

CPU and Metal server builds use the engine revision in [server/go.mod](server/go.mod). The CUDA server build uses a [Go workspace](scripts/server.work) to link the engine in this checkout with the matching `.cache/libwingman_cuda.a`. To test local engine edits with the server, run `GOWORK="$PWD/scripts/server.work" go test ./server/...` from the project root.

The [Go program](pkg/model/qwen/plan.go) describes the 40-layer text decoder with four residual streams, lexical embeddings, gated delta recurrence, indexed attention and eight routed experts plus a shared expert. The [Metal host](internal/gpu/metal_darwin.m) and [CUDA host](internal/gpu/cuda.cu) use the same [projection kernels](internal/kernels/projection/dense.inc) and [portable kernels](internal/kernels/portable.h). The Metal host compiles the embedded source once per engine.

On Apple silicon, Metal uses one command buffer per prompt chunk. [Dense projections](internal/kernels/projection/prefill.metal) accumulate in FP32. For Muse with FP32 KV, wide prefill projections use FP16 operands from 48 tokens per batch. On INT4 projections with at least 4,096 output channels and whole blocks of 128 tokens, the GPU converts the input once and shares each tile of weights across 128 tokens. Smaller batches and devices without enough workspace use 64-token tiles. Short verification batches keep FP32 operands. On long Muse prompts the [Metal scheduler](internal/gpu/metal_darwin.m) divides attention into smaller batches so the projections can still use 512 tokens at a time. Sliding layers use only the visible window for each score row. [Routed experts](internal/kernels/experts/route.metal) share unpacked weights across up to 32 tokens. Recurrent kernels advance in token order. Only the last prompt row needs the vocabulary projection. Short expert batches and Muse verification blocks can multiply directly in SIMD-group registers. Ordinary decode uses one command buffer per step.

Both GPU backends [reuse temporary buffers](internal/graph/scratch.go) for intermediate results with disjoint lifetimes. Each layer keeps its own recurrent history for chat and prompt reuse. The GPU sizes each chunk using the number of visible keys. It bounds the score workspace separately from KV storage. On long Qwen4 prompts, Metal and CUDA can limit each score row to 2,048 selected keys plus up to three unpooled tokens per head with FP32, INT8 or INT4 KV. The [CUDA prefill kernels](internal/kernels/attention/compact.cuh) unpack only the selected blocks, sharing each key across eight query heads and each value across four. The [CUDA test](testdata/attention.cu) checks the output against dense masked attention with the same KV precision, including a batch that ends at position 131,072.

The [Metal selector](internal/kernels/attention/selector.metal) and [CUDA indexer](internal/kernels/attention/index.cuh) score four learned query heads against 128-channel keys. Qwen4 selects 512 four-token blocks. Mistral selects 2,048 individual positions with signed head weights. On eligible prompt tiles, Metal uses FP32 SIMD-group matrix products. CUDA uses BF16 Tensor Cores with a leading term and two residual products. Both find a coarse cutoff, bound the possible score error using the query and key norms, and recompute candidates near the cutoff using the original FP32 reduction. The final radix pass breaks ties by earliest position. Standalone scores and short tails retain the original dot products.

The [CUDA selector](internal/kernels/attention/selector.cuh) can emit ordered block offsets directly. The [Metal dispatcher](internal/gpu/metal_darwin.m) groups ranking, scoring, softmax and mixing so they agree on one compact layout. Both preserve the accumulation order within a lane. The [Metal](testdata/attention.m) and [CUDA](testdata/attention.cu) tests compare selected positions and attention outputs with reference kernels, including signed scores, near ties, zero queries and partially filled blocks.

On macOS 15 and later, Wingman requests [Metal residency](https://developer.apple.com/documentation/metal/mtlresidencyset) for mapped weights while validating subsequent files on unified-memory devices. It stops adding weights above the recommended working set and ends the request after the first GPU command completes. This follows the idea behind [Splash’s residency management](https://github.com/incoai/splash/blob/f3e5792cbc15d0faeea8236c0e62cb3caba0f9d4/runtime/metal/Residency.hpp). Set `WINGMAN_METAL_RESIDENCY=0` to disable the loading hint.

The prompt batch controls how many input tokens the GPU processes together. Lower it to reduce temporary memory use. For Qwen4 and Mistral, `WINGMAN_METAL_BATCH` defaults to 512 and accepts 1–1,024. `WINGMAN_CUDA_BATCH` defaults to 2,048 and accepts 1–2,048. For Muse the default and maximum are 512 on Metal and 1,024 on CUDA. Inkling uses up to 512 on Metal and 2,048 on CUDA. Its sliding attention reserves 2,048 extra slots so a prompt chunk never overwrites keys it still needs. Use `WINGMAN_METAL_GROUPED=0 task bench` to disable grouped experts.

`task test-gpu` compares device logits with Go at source, 4-bit and 8-bit precision. The small test model exercises both attention types, including block selection. The published context limit comes from the model metadata. Qwen4 indexes blocks of keys. Mistral indexes individual keys. Both allocate the index up front. With Qwen4 and Muse on Metal, [linear KV buffers](internal/gpu/cache.go) start at up to 4,096 positions and grow in multiples of 4,096 up to the context limit. They retain the largest allocation until the engine closes. Muse’s 13 full-attention layers start at 104 MiB for FP32 KV and grow to 3.25 GiB at 131,072 tokens. Its 39 sliding layers keep 195 MiB of FP32 KV at this context size. The assistant has a separate cache. Mistral and Qwen4 on CUDA reserve KV up front.

### Matrix operations on the M4 Max

The 40-core [M4 Max](https://support.apple.com/en-us/121554) reported `applegpu_g16s`, [Apple9](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf), Metal 4, 32 lanes per SIMD group and 32 KiB of threadgroup memory. Wingman uses 8×8 SIMD-group matrices on the GPU. The CPU separately reports SME and SME2. The probe below ran FP32, FP16 and BF16 outer products into FP32, and signed INT8 into INT32, with a 512-bit streaming vector length. These Metal shaders don't use the CPU matrix unit or the separate Neural Engine.

[Metal Performance Primitives](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf) accepts low-bit tensor types on this GPU. Apple describes [dedicated GPU Neural Accelerators](https://developer.apple.com/videos/play/tech-talks/111432/) starting with M5 and A19. Earlier GPUs run optimized shaders. A successful INT4 or FP4 operation on the M4 therefore tells us which formats we can submit, without establishing a native low-bit instruction.

The optional [probe](testdata/metal-matrix.mm) checks every output and times a 16×16×512 product with reused inputs. On the Max, median rates across seven timings were 15.04 TOP/s for FP16 × FP16, 13.64 for FP16 × INT4, 11.06 for FP4 × FP4 and 10.14 for FP16 × MXFP4. These are hot matrix products. Qwen4's affine INT4 weights also need a per-group scale and offset. Muse's NVFP4 and Mistral's MXFP4 use different block sizes and scales.

```sh
# Optional on Apple silicon with the macOS 27 SDK and Metal 4.1
mkdir -p .cache
clang++ -O2 -std=c++17 -mcpu=native -fobjc-arc -framework Foundation -framework Metal \
  testdata/metal-matrix.mm -o .cache/metal-matrix
.cache/metal-matrix
```

### DGX Spark

Run from a checkout on the Spark with Go, Task, curl, a C++ compiler and a CUDA toolkit supporting the GB10. Put `nvcc` on PATH. The first GPU build compiles for the local device and links the CUDA runtime statically. The NVIDIA driver is still required. Set `CUDA_HOME` for a nonstandard toolkit root or `CUDA_ARCH` to override `native`.

```sh
task test-gpu BACKEND=cuda
task bench-chat MODEL=/data/wingman/models/Qwen4-35B-A3B BACKEND=cuda
```

On CUDA, the [router](internal/kernels/experts/route.cuh) groups tokens by expert and reduces the result in top-k order. Its [matrix kernel](internal/kernels/experts/tensor.cuh) accepts BF16, affine INT4 and INT8, and MXFP4 experts. It also handles Inkling’s interleaved NVFP4 and MXFP8 experts. The first expert projection packs its output directly into the order used by the second projection. The [dense kernel](internal/kernels/projection/tensor.cuh) accumulates in FP32 and can combine Qwen4’s gate projection and mixing of four residual streams in one launch. Wide INT4 and uncalibrated NVFP4 Muse projections use FP16 operands with the input converted once per projection for prompt batches of at least 48 tokens with FP32 KV. Other high-precision tensor paths use a leading BF16 value and a BF16 residual. The [native NVFP4 kernel](internal/kernels/projection/nvfp4.cuh) handles calibrated Muse MLP projections on supported Blackwell devices.

With FP32 KV and a compatible CUDA 12+ build, fused attention processes prompt batches of at least 32 tokens. It uses temporary FP16 query, key and value vectors with FP32 accumulation and an online softmax. Verification and decode still use the FP32 KV cache.

- Muse INT4 and higher-precision NVFP4 automatically use a [16-head kernel](internal/kernels/attention/muse_flash.cuh) up to position 262,144. A warp shares each key and value across the 16 query heads. Full prompt batches can continue after the sliding window wraps. Muse with only the FP4 switch keeps FP32 attention. Its [sliding-window kernel](internal/kernels/attention/window.cuh) preserves the order of the separate reductions.
- For Qwen4 and Mistral 5 with packed dense weights, or for Inkling, set `WINGMAN_CUDA_FP16=1` to enable [fused attention](internal/kernels/attention/flash.cuh) through 131,072 tokens. Inkling processes eight consecutive positions together and accounts for its learned relative biases and attention sink. At the limit, Inkling uses 512 MiB of temporary space for the FP16 keys and values. Beyond it, the engine switches to smaller prompt batches and separate attention kernels.

To isolate CUDA paths in benchmarks, set `WINGMAN_CUDA_GROUPED=0`, `WINGMAN_CUDA_ATTENTION=0` or `WINGMAN_CUDA_TENSOR=0` individually.

## Wingman server

The short smoke tests here use a 4,096-token context on port 8080. For a long-lived server with a larger window, use the [coding agent commands](#coding-agents) on port 8081. The server binds to loopback without authentication.

```sh
task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=4096
```

For the Spark, use the same setup as the CLI. For example, serve Muse on loopback with the following command.

```sh
task server MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4 NAME=muse BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=4096
```

The [server module](server/go.mod) registers the [local provider](server/local/completer.go) with `config.RegisterCompleter` and mounts Wingman's `server/openai` handler at `/v1`. Run these requests on the server host. Use `muse` as the model ID for the Spark example.

```sh
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32,"stream":true}'
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","input":"Hello!"}'
```

The provider maps text history, scoped instructions, stop strings, output limits, reasoning markers, function calls and results, finish reasons and token usage. It uses Wingman's protocol adapter for tools and strict JSON schema validation. The provider forwards reasoning effort to each [model template](#sampling-and-reasoning-effort). The server uses greedy sampling by default. Pass `-- -model-sampling` to `task server` to enable the model preset for every request. This Wingman completion interface has no per-request temperature field.

For CUDA and Metal, `-gpu-sampling` (`Options.GPUSampling`) moves greedy selection, full-vocabulary temperature sampling and top-k sampling up to 128 candidates onto the device after prefill. It supports all model presets, presence penalties, min-p and top-p within a top-k shortlist. Built-in autoregressive predictors can also select greedy proposals on the device.

The engine keeps the first draw on the host for prompt reuse. It also uses the host for larger shortlists, top-p without a shortlist, constrained replies and speculative verification. Device math can change a draw close to a cutoff, so the option defaults to off.

On CUDA, `-cuda-graphs` (`Options.CUDAGraphs`) captures the kernels for single-token target decoding and replays them with the current token and position. The first decode in each position range pays the capture cost. Switching history buffers also requires a new capture. Multi-token prefill, media-bound commands and speculative verification use ordinary dispatch. If capture is unavailable the engine falls back to ordinary decoding. The final Go chunk reports `CUDAGraphReplays`, excluding initial captures.

Both flags work independently in `wingman run` and the server. For example, to try both on the server, run

```sh
task server REPO=Qwen/Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 -- -gpu-sampling -cuda-graphs
```

To compare sampled decode throughput on the same prompt, run the following command with and without `GPU_SAMPLING=1 CUDA_GRAPHS=1`. Check the token checksum across runs. `RETRY=1` also checks that the cached retry returns exactly the same token IDs. On Metal, omit `CUDA_GRAPHS`.

```sh
task bench-sampled MODEL=Qwen4-35B-A3B BACKEND=cuda PROMPT="Write a Go Markdown renderer with unit tests." \
  GENERATE=96 RUNS=2 RETRY=1 GPU_SAMPLING=1 CUDA_GRAPHS=1
```

### Structured output

Use `response_format` in Chat Completions or `text.format` in Responses. Both support `json_object` and `json_schema`. The engine checks each candidate token against the grammar before sampling.

```sh
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","input":"What is the capital of France?","text":{"format":{"type":"json_schema","name":"answer","strict":true,"schema":{"type":"object","properties":{"capital":{"type":"string"}},"required":["capital"],"additionalProperties":false}}}}'
```

In Go, set `Request.JSONSchema` to a schema map. An empty map accepts any JSON value. For chat, the engine adds the schema to the instructions. A raw prompt stays unchanged.

* `tool_choice: "required"` (`Request.RequireTool`) selects one declared function and constrains its arguments to that function's object schema.
* A strict function (`Request.StrictTools`) or a response schema alongside tools allows one constrained call or a direct answer. Ordinary automatic tool selection keeps the model's native syntax. The engine never executes the function.
* Supported constraints include JSON types and type unions, nested objects and arrays, `properties`, `required`, `additionalProperties`, `items`, minimum and maximum item, property and string lengths, integer bounds, scalar `enum` and `const`, standalone `anyOf` and nonrecursive local definition references. Unsupported assertions such as `pattern` return an invalid request.
* Constrained replies use direct target decoding with reasoning off. Omit stop strings. Streaming clients receive the complete value or call after validation. If the context or generation budget runs out first, the terminal chunk reports the limit and usage without exposing partial JSON.

### Speech HTTP requests

Start one server per checkpoint in separate terminals. Each registers its own model ID under `/v1/models` and accepts requests up to 25 MiB.

```sh
task server REPO=ResembleAI/chatterbox-turbo BACKEND=metal LISTEN=127.0.0.1:8082
task server REPO=openai/whisper-large-v3-turbo BACKEND=metal LISTEN=127.0.0.1:8083
```

```sh
curl -fSs http://127.0.0.1:8082/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Good morning!","voice":"default","response_format":"wav"}' \
  -o /tmp/greeting.wav

curl -fSs http://127.0.0.1:8083/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@/tmp/greeting.wav \
  -F language=en -F response_format=verbose_json
```

Speech defaults to WAV. Request `pcm` for raw signed little-endian 16-bit mono audio at 24 kHz. MP3, AAC, FLAC and Opus output require FFmpeg. Use `voice: "default"` or an inline `data:audio/wav;base64,...` reference. The server accepts normal speed and no extra voice instructions. Transcription supports `json`, `text`, `verbose_json`, `srt` and `vtt`. Send `prompt` as an optional multipart field. The server returns each completed inference as a single result, including when using the streaming response envelope.

### Jina HTTP requests

Start one checkpoint per server. Each exposes `/v1/models` and the operation listed in the [Jina table](#jina). Run these server commands in separate terminals or substitute the port of an existing instance.

```sh
task server REPO=jinaai/jina-embeddings-v5.1-omni-small NAME=omni BACKEND=metal LISTEN=127.0.0.1:8080
task server REPO=jinaai/jina-reranker-v3.5 NAME=rank BACKEND=cpu LISTEN=127.0.0.1:8081
task server REPO=jinaai/jina-decision-v1 NAME=decision BACKEND=metal LISTEN=127.0.0.1:8082
```

```sh
curl http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"omni","input":["Where is Bern?"],"task":"retrieval","prompt_name":"query","dimensions":256}'
curl http://127.0.0.1:8081/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"rank","query":"Where is Bern?","documents":["Paris is in France.",{"text":"Bern is in Switzerland."}],"top_n":1}'
curl http://127.0.0.1:8082/v1/decisions -H 'Content-Type: application/json' \
  -d '{"model":"decision","state":"Customers cannot publish.","questions":{"blocked":{"type":"noul","instructions":"Is publishing blocked?"}}}'
```

Embeddings accept a single input or a batch. Each input can be a string or an object with `text`, `image` (base64 image data URL), `video` (array of image data URLs), `fps` and `audio` (mono 16 kHz samples). A nested array such as `"input":[["Caption",{"image":"data:image/png;base64,..."}]]` combines the parts into one vector. Use `encoding_format` of `float` or `base64`. The server limits requests to 4 MiB and reads inline data only.

Reranking also accepts `instruction`, `return_documents` and `return_embeddings`. Decisions support the keyed JSON format used by the CLI and Wingman's text `input` with a `questions` array of `predicate`, `choice` or `score` questions.

### Concurrent generation

Use `-parallel 2` (`Options.Parallel` in Go) to let two independent text generations take turns on the same CPU, Metal or CUDA executor. The default is one active generation. Each active request needs its own decoder history. The model weights and temporary workspace stay shared.

```sh
task server REPO=Qwen/Qwen4-35B-A3B CONTEXT=4096 -- -parallel 2 -session-cache-mib 1024
```

The server queues excess requests. A nonempty `prompt_cache_key` serializes turns for that conversation while unrelated keys can proceed. Requests without a key can run together with independent histories. Use distinct keys for agents and reviews that need reliable follow-up cache hits.

Each request renders and tokenizes its prompt, compiles schemas and hashes images before it takes the executor, so long or rejected prompts do not pause other readers. The scheduler releases the executor after each output token, including hidden reasoning. A slow reader keeps its active slot while other admitted requests make progress. Cancel unused requests or break out of the Go iterator to release the slot. Closing the engine rejects queued requests and waits for active iterators to return.

On Metal and CUDA, ordinary text generations can decode together. Each submission groups up to eight ready sessions, limited by the backend batch size. Requests join or leave between tokens. The GPU shares projection and expert work while each row keeps its own position, attention and recurrent history. The terminal Go chunk reports `BatchedTokens` for decode steps that actually ran in a group. The first token comes from prefill. CPU generation, speculative decoding, device-side sampling, media requests and expert offloading use individual turns.

Long text prompts yield after one native GPU batch or 128 tokens on CPU. With multiple active requests, CUDA caps its turn at 512 tokens. Set `-prefill-quantum 256` (`Options.PrefillQuantum`) to use a fixed upper bound with `-parallel` greater than one. Smaller values shorten pauses for other readers and can slow down prompt processing. Changing the batch size can affect rounding and token selection. Prompts containing media stay intact to preserve attention across image patches.

#### Measure concurrent generation

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=metal CONTEXT=4096 CLIENTS=4 PARALLEL=4 \
  EXPERT_GROUP_SIZE=64 KV_BITS=8 GENERATE=32 RUNS=3
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 CLIENTS=4 PARALLEL=4 \
  EXPERT_GROUP_SIZE=32 KV_BITS=32 GENERATE=48 RUNS=3
```

[This benchmark](serving_bench_test.go) releases `CLIENTS` requests together. It first serves them one at a time, then admits up to `PARALLEL` at once. Set `CLIENTS` higher than `PARALLEL` to include queued work. Each client gets the same numbered city-list prompt on every run and a fresh cache key. Each engine warms up with a separate prompt. All runs must match the first serial run’s greedy token IDs and finish reason for each client.

Output tokens/s includes queueing, prefill and decoding through the last completion. `all_first_ms` measures how long it takes for every client to sample its first token. The task reports medians across runs and sums generated tokens and batched decode steps. The first token comes from prefill and is excluded from the step count. Model loading, warmup and HTTP overhead are outside the timing. Use `KV_BITS=8 PAGED_KV=1` to test paged INT8 KV or `PREFILL_QUANTUM=16` to split the parallel prefill turns.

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

Use `-paged-kv` (`Options.PagedKV`) in the CLI or server to reserve the context address range and commit physical pages as linear keys, values and predictor history grow. An edit or a new conversation can give back unused suffix pages. Sliding windows, recurrent state, sparse indexes and small buffers keep their ordinary allocations. This option works with FP32, INT8 and INT4 KV and keeps prompt snapshots compatible with unpaged runs.

CPU on Linux and macOS uses demand-paged anonymous memory. Metal binds no-copy views of the live pages. CUDA requires virtual memory management support and maps device allocations at the GPU's minimum granularity. On the GB10 that is 2 MiB per page. Each paged GPU buffer initially holds one page. Attention kernels still see contiguous rows.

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

### Generation metrics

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

### Prompt reuse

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

#### Sharing prompts across conversations

Keys are isolated by default. On a trusted server use `-shared-prefix` (`Options.SharedPrefix`) with a positive `-session-cache-mib` to reuse a matching prompt from another idle conversation. Enable it only when all clients can share a cache. Hit counts and timing can reveal whether a prompt has appeared before.

```sh
task server REPO=Qwen/Qwen4-35B-A3B BACKEND=cuda CONTEXT=32768 -- -session-cache-mib 2048 -shared-prefix -paged-kv
```

Use a different `prompt_cache_key` for each agent. For repeated system instructions and tools, mark the common boundary on each request. Recurrent models such as Qwen4 need a saved boundary at or before the first change. Interval checkpoints also work. Pure attention can branch from matching live text rows. The search checks the exact token IDs, each image and expiration, stops at the marked prompt, and ignores generated continuations and other keys' disk files. Explicit mode without a marker disables both reads and writes.

The Go terminal chunk includes `SharedTokens` in `CachedTokens`. CPU and Metal copy the matching history into private storage. With CUDA and `-paged-kv`, `SharedKVBytes` counts complete target KV pages mapped directly from the other conversation. Partial pages and mutable decoder state stay private. An edit detaches affected pages before the first write. The retention budget and `SessionBytes` conservatively charge the full mapped size to each conversation, even when physical pages are shared.

On the GB10, Qwen4-35B-A3B with INT4 weights, paged FP32 KV and a 4,096-token context reused 1,236 of 1,249 prompt tokens under a different key. The two conversations shared 40 MiB of CUDA pages. Enabling prefix sharing reduced median time to first token from 697.43 to 105.89 ms across three runs. All four greedy output tokens matched in each pair.

To compare sharing off and on in the same build, run the following serial test. Each round seeds an explicitly marked passage from [bench.txt](testdata/bench.txt) before timing a second question under a fresh key. The task checks the shared token count, raw output IDs and finish reason, and reports mapped CUDA bytes as `shared_kv_bytes`.

```sh
task bench-serving MODEL=Qwen4-35B-A3B BACKEND=cuda CONTEXT=4096 SESSION_CACHE_MIB=8192 \
  SHARED_PREFIX=1 PAGED_KV=1 GENERATE=4 RUNS=3
```

#### Prompt reuse measurements

Run `task bench-chat` to compare the full token sequence and measure time to first visible text, including any private reasoning first. It tests a follow-up, a simulated tool exchange rendered as text and a retry. Each measurement is a single request on a warm engine. These results use Qwen4 4-bit with ordinary decoding.

| Device | Request | Reused / input tokens | Cached | Empty cache |
| --- | --- | ---: | ---: | ---: |
| DGX Spark | Follow-up | 150 / 168 | 99.13 ms | 200.73 ms |
| DGX Spark | Tool result | 169 / 233 | 144.26 ms | 236.79 ms |
| DGX Spark | Retry | 233 / 233 | 0.49 ms | 232.03 ms |
| MacBook Air M4 | Follow-up | 150 / 168 | 216.15 ms | 709.85 ms |
| MacBook Air M4 | Tool result | 169 / 233 | 334.08 ms | 925.58 ms |
| MacBook Air M4 | Retry | 233 / 233 | 15.05 ms | 1038.01 ms |

For the tool-result turn with speculation enabled, `task bench-chat` measured the following times to first visible text. These include prefill and any private reasoning. Use `MTP=1` for the built-in predictors or `ASSISTANT=…` for Muse.

| Device | Checkpoint | Method | Reused / input tokens | Cached | Empty cache |
| --- | --- | --- | ---: | ---: | ---: |
| DGX Spark | Qwen4 4-bit | MTP, 1 guess | 169 / 233 | 139.06 ms | 234.64 ms |
| DGX Spark | Qwen4 4-bit | MTP, 2 guesses | 169 / 233 | 138.60 ms | 233.73 ms |
| DGX Spark | Muse INT4, INT24 decode | DFlash-2 tree, 11 proposals | 292 / 361 | 192.97 ms | 402.52 ms |
| DGX Spark | Muse NVFP4, higher-precision activations | DFlash-2 tree, 3 proposals | 292 / 361 | 210.80 ms | 429.55 ms |
| DGX Spark | Mistral 5 Nano INT8 / MXFP4 | MTP | 146 / 199 | 893.93 ms | 932.74 ms |
| DGX Spark | Inkling-2-Mini | DSpark | 157 / 242 | 1,495.66 ms | 1,579.50 ms |
| DGX Spark | Inkling-2-Mini, FP16 prefill | DSpark | 157 / 242 | 1,499.63 ms | 1,576.89 ms |
| MacBook Air M4 | Qwen4 4-bit | MTP, 1 guess | 169 / 233 | 396.65 ms | 1204.89 ms |
| MacBook Air M4 | Qwen4 4-bit | MTP, 2 guesses | 169 / 233 | 360.28 ms | 1141.92 ms |
| MacBook Air M4 | Muse INT4 | DFlash-2 tree, 7 proposals | 292 / 361 | 2831.57 ms | 9050.10 ms |
| MacBook Air M4 | Muse NVFP4, higher-precision activations | DFlash-2 | 292 / 361 | 3492.49 ms | 11843.76 ms |

#### Retrying a long generation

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

#### Editing the question after a large project prompt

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

We split the [17-tool coding request](#coding-agent-measurements) just before the question, left out `prompt_cache_key`, and edited the wording of the question. For the empty-cache check we sent the edited request under a new key. The table measures time to the validated `read` call on the **edited** request. Each pair produced identical tool arguments. Splitting the content can add separators and change the input length.

| Device | Model | Reused / input tokens | Cached | Empty cache |
| --- | --- | ---: | ---: | ---: |
| DGX Spark | Qwen4 INT4, MTP 2 | 18,194 / 18,271 | 0.60 s | 9.25 s |
| DGX Spark | Muse INT4, INT24 decode, tree 11 | 17,162 / 17,234 | 1.69 s | 20.67 s |
| MacBook Air M4 | Qwen4 INT4, ordinary | 18,194 / 18,271 | 2.55 s | 136.89 s |
| MacBook Air M4 | Muse INT4, tree 7 | 17,162 / 17,234 | 12.64 s | 583.92 s |

These are single requests with a 131,072-token capacity. For a growing conversation where you append each tool result, use automatic reuse. Explicit mode limits reuse to the marked prefix.

### Coding agent comparison

We replayed a Wingman Agent `5daff527` request with 17 tools and the complete `engine.go`, `internal/checkpoint/weight.go` and `prefix.go` from `8a52127`. The question asked for one read of `paths.go`, the snapshot and packed-weight directories and the exact INT4 cache layout. The client checked the path and returned the numbered file. It never ran model-generated commands.

Each time is a median of three replays per build, alternating the order. Each replay started a fresh server with a 131,072-token window and an empty prompt cache. We used greedy decoding, reasoning effort set to none and a 768-token limit per turn. Tokenizers and reply lengths differ.

**Prior tool** uses `0748d89`. **Tool** measures [the updated engine](#reducing-work-before-the-first-tool-call) at `9c329ef` from submission to the complete call. **Text** measures the wait for visible text after submitting the file. **Both** includes both completed responses. Times exclude server startup.

| Machine | Model and predictor | Input tokens | Prior tool | Tool | Text | Both | Reply tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Max | Qwen4 | 18,984 | 24.51 s | 23.23 s | 0.68 s | 29.45 s | 289 |
| M4 Max | Qwen4, MTP 2 | 18,984 | 24.48 s | 24.03 s | 0.74 s | 28.01 s | 289 |
| M4 Max | Mistral 5 Nano, MTP 1 | 18,444 | 54.47 s | 48.86 s | 5.34 s | 58.56 s | 301 |
| M4 Max | Muse INT4, tree 7 | 17,853 | 128.20 s | 117.21 s | 16.36 s | 141.64 s | 485 |
| M4 Max | Muse NVFP4, tree 3 | 17,853 | 143.70 s | 121.26 s | 23.61 s | 166.35 s | 606 |
| Spark | Qwen4 | 18,984 | 9.14 s | 7.86 s | 0.36 s | 14.55 s | 309 |
| Spark | Qwen4, MTP 2 | 18,984 | 9.03 s | 7.92 s | 0.37 s | 12.29 s | 309 |
| Spark | Mistral 5 Nano, MTP 1 | 18,444 | 15.89 s | 15.55 s | 4.64 s | 24.71 s | 302 |
| Spark | Muse INT4, tree 11 | 17,853 | 21.21 s | 20.18 s | 9.43 s | 35.26 s | 485 |
| Spark | Muse NVFP4, tree 3 | 17,853 | 24.00 s | 22.68 s | 12.52 s | 43.19 s | 446 |
| Spark | Muse NVFP4, FP16 + FP4, tree 3 | 17,853 | 16.68 s | 16.27 s | 14.08 s | 39.43 s | 503 |
| Spark | Inkling-2-Mini, DSpark 1 | 23,109 | 19.17 s | 18.99 s | 18.47 s | 53.89 s | 745 |

Qwen4 used INT4 weights with 64-value expert groups and INT8 KV on the Max or FP32 KV on the Spark. All other models used FP32 KV. Mistral kept its MXFP4 experts with INT8 dense weights. Each Muse Glimmer 1.5 30B checkpoint used its matching DFlash-2 assistant. On CUDA, Qwen4 and Mistral enabled FP16 prefill, Muse INT4 enabled INT24 decode, and Inkling enabled FP16 and FP4.

All 72 replays returned `affine-q4-bf16-ls-v3`. Within each row, all six answers and their retries matched byte for byte. Small timing differences may reflect run-to-run variation. See the [128K and 256K coding measurements](#128k-and-256k-coding-on-the-m4-max-and-spark) for longer first requests.

### 128K coding agent test on Metal

The [Qwen4 MacBook Air command](#macbook-air-m4-32-gb) allows 131,072 tokens across the input and reply. With INT8 KV the target’s KV and index start at **205 MiB**, reach **385 MiB** for the exchange below and can grow to **1.56 GiB** at full capacity. The [MTP predictor](pkg/model/qwen/plan.go) stores four FP32 residual streams per position. On Metal its history starts at 128 MiB, reaches 640 MiB in this exchange and could reach 4 GiB at full capacity. These sizes exclude weights, predictor KV and scratch space.

We captured a local Wingman Agent `wingman exec` request and replayed it through `/v1/responses` with greedy decoding and reasoning off. It contained the agent instructions, session context, five project files and 17 tools. The rendered input was **18,268 tokens**. The tool definitions and calling instructions accounted for 4,963 of those tokens. This measures a partially filled window. The separate [Metal kernel test](testdata/attention.m) compares attention at the last position of 128K and 256K windows against the dense reference using synthetic keys and values.

| Turn | Input tokens | Reused | First event of interest | Total | Output tokens |
| --- | ---: | ---: | --- | ---: | ---: |
| Ask for a review of path resolution | 18,268 | 0 | Tool call at 97.66 s | 97.69 s | 26 |
| Return the contents of `paths.go` | 18,966 | 18,293 | First text at 4.17 s | 11.50 s | 179 |
| Repeat the follow-up | 18,966 | 18,966 | First text at 30 ms | 7.45 s | 179 |

This run used 256-token batches, standard 32-value groups and ordinary decoding. The table excludes 7.55 s of startup with an existing weight cache. [Two MTP guesses](#coding-agent-measurements) produced the same answer and cut the fully cached retry to 5.34 s.

With 64-value groups and 512-token batches, all six runs produced the same 295-token answer and repeated it on retry. The first tool call ranged from 107.56 to 110.40 seconds with ordinary decoding and from 103.77 to 120.58 seconds with two MTP guesses. On the fully cached retry, the median time for the complete reply was 13.76 seconds with ordinary decoding and 8.74 seconds with MTP.

The server accepts [native Qwen4 function and parameter tags](pkg/model/qwen/tools.go) and JSON tool calls. If the model ends its turn immediately after a complete JSON call inside `<tool_call>`, the [decoder](server/local/decode.go) can validate it without the closing tag. A token limit, context limit or custom stop sequence cannot close a call this way.

#### Full-window test on Metal

These earlier runs compare the two Macs on the same input. For newer M4 Max results see [reducing work before the first tool call](#reducing-work-before-the-first-tool-call). Each run fills the window with a single prompt from *I promessi sposi* followed by **128 greedy decode steps**. Qwen4 uses INT4 weights, 64-value groups for routed experts, INT8 KV, 512-token prompt batches and ordinary decoding. Prefill covers the entire input. The [coding agent test](#128k-and-256k-coding-on-the-m4-max-and-spark) reserves space for a tool result and reply.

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

We added 37 source files from this checkout to the [17-tool request](#coding-agent-measurements). The input grew to **125,975 tokens**. The question asked for a single `read` of `paths.go`, an explanation of model and weight paths, and the INT4 cache layout string from [weight.go](internal/checkpoint/weight.go). The string appeared once, about 59K tokens into the input. The file returned by the tool did not contain it. We omitted `prompt_cache_key`, used greedy decoding with reasoning off, and allowed up to 768 tokens per turn.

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

With the [prefill changes](#reducing-work-before-the-first-tool-call), Qwen4 returned a complete `read` for `paths.go` in **2m 32s at 128K** and **5m 21s at 256K** on the M4 Max. On the Spark with FP32 KV the waits were **52s** and **2m 02s**.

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

Times are medians of three fresh replays per build, varying which build ran first. Mac timings varied with sustained load. At 128K the earlier build took 159.7–167.2 s and the updated build took 151.4–162.1 s. The updated build was slower in one of those three pairs. The [paired batch comparison](#reducing-work-before-the-first-tool-call) alternates shorter sections to limit this effect.

In a separate trial we started one fresh process per long prompt and timed from launch through the complete call. These single runs varied independently of the medians above. With warm files, the updated engine took 151.88 s at 128K and 305.97 s at 256K on the M4 Max. The Spark took 54.75 s and 125.13 s with FP32 KV, or 66.67 s and 138.36 s with INT8 KV.

These long runs used Qwen4 INT4 with 64-value expert groups and no MTP. Batches had up to 512 tokens on Metal and 2,048 on CUDA. We enabled `WINGMAN_CUDA_FP16=1` on the Spark. The FP32 KV rows use FP16 inputs for eligible projections. The [M4 Air](#coding-with-a-nearly-full-window) took **13m 19s** with the same token count and Metal settings on an earlier capture with different files. Use the [fixed-text comparison](#full-window-test-on-metal) for identical input.

The prompts included 42 and 110 files from `8a52127`. The INT4 layout appeared once near tokens 58,541 and 123,797 respectively. Every answer recovered `affine-q4-bf16-ls-v3` and described the path overrides and defaults. Within each row, replies matched the earlier build and the retry byte for byte. The server reused 126,000 of 126,627 input tokens at 128K and 257,072 of 257,699 at 256K. Only 627 new input tokens needed processing.

#### Repeat the first tool call

Install Qwen4 and Wingman Agent, then run these from an engine checkout containing commit `8a52127`. The [benchmark](scripts/bench-agent) starts its own server on loopback and prints one JSON result. `SIZE=small` uses three source files. The larger sizes use the [same ordered files and question](scripts/bench-agent/sources.json) as the table above.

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

### Muse on the Air

Muse evaluates all of its [dense text layers](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/muse_glimmer.py) for every input token. Its 52 layers perform about 25.2 billion weight multiplications per token in the main attention and feed-forward projections. DFlash-2 can verify several output tokens together. It still has to read the whole prompt once.

We also ran the same 17,232 input token IDs through a standalone MLX 0.33.0 implementation on this Air. It used the official INT4 language weights with FP16 activations and KV, 512-token batches and no assistant. It took 579.16 seconds to reach the first token (29.75 tokens/s). The first ten greedy token IDs matched Wingman. This is a cross-check on the cost of the dense model. The activation precision, prompt pipeline and cache differ.

For a question about one file, we replayed the request with just the `read` schema, brief instructions and the question. We kept the INT4 model, seven-proposal tree and 131,072-token capacity fixed. The smaller request omitted the five project files and used automatic prefix matching without a cache key.

| Prompt | Input tokens | First sampled token | Validated read call | First text after file | Both turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full agent, 17 tools | 17,232 | 550.25 s | 558.58 s | 52.85 s | 635.14 s |
| One tool, brief instructions | 555 | 16.64 s | 32.22 s | 31.83 s | 82.49 s |

Both called `read` on `paths.go` and explained the two directory settings correctly. The shorter prompt produced a different answer. It is a separate workload. For a general-purpose agent, keep the project instructions and tools it needs.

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

We also tried the [image projection path](internal/gpu/metal_darwin.m) for Qwen4 text on the M4 Max. A prototype cached 342 unpacked FP16 matrices at a cost of 2.99 GiB. After warmup it reached 947 versus 822 tokens/s at 8,192 tokens (four runs per mode, median). At 130,944 tokens the text kernel at the time took 193.84 seconds and the prototype took 198.34 seconds in one paired run. CPU tests ran during part of the first pass. The prototype agreed on 118 of 128 next-token choices for the same continuation. We kept the existing text kernel.

Qwen4 selects eight routed experts per token plus a shared expert. In a separate Metal profile with an earlier tool format, each batch touched **197 of 256 experts per layer** on average. We measured 35 full batches of 512 tokens across 40 layers. In ten sampled batches, Metal spent 30.3% of measured GPU time on routed expert computation, 37.3% on other projections including shared experts, 14.9% on attention and 0.6% on choosing experts. These percentages describe the measured GPU work, excluding server and scheduling time.

[ds4](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L62846-L62930) switches between small row operations and grouped matrix multiplication. [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py) groups token assignments by expert and aligns the groups to tiles. [oMLX](https://github.com/jundot/omlx/blob/ac72c2f80a8d4d4888c8d7765382e117b39c8361/omlx/patches/moe_routes.py) uses indices to read original token rows. Wingman’s [Metal kernels](internal/kernels/experts/route.metal) already group assignments and share the input to the gate and up projections. For subsequent agent turns, [prefix reuse](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) skips this work for matching input.

### Prompt formats

The [Gemma](pkg/model/gemma), [Qwen](pkg/model/qwen), [Muse](pkg/model/muse), [Mistral](pkg/model/mistral) and [Inkling](pkg/model/inkling) packages implement model-specific text rendering and tokenization in Go. Qwen, Muse and Inkling include the downloaded Jinja templates as references. [Golden tests](template_test.go) check supported text examples. The runtime does not interpret arbitrary Jinja templates. Mistral uses Tekken v15 control tokens.

The Go API accepts `Request.Tools`, assistant `Message.ToolCalls` and named tool results. Muse uses ATEM messages and Inkling uses named JSON invocations. Qwen4 uses [function and parameter tags](pkg/model/qwen/render.go) for assistant calls and a separate tool message for each result. Mistral uses [Tekken control tokens](pkg/model/mistral/tokenizer.go) for available tools, calls, arguments and results, following the [ds4 Mistral renderer](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_server.c#L3597-L3667). The engine emits native Gemma, Muse, Inkling and Mistral calls in `Chunk.ToolCall`. The [server decoder](server/local/decode.go) also handles Qwen4 function tags and JSON inside `<tool_call>`. The server validates tool names and arguments. Only the client runs tools.

## Embed the core

```go
model, err := engine.Open("Qwen4-35B-A3B", engine.Options{Backend: "cpu", Bits: 4})
if err != nil {
    return err
}
defer model.Close()
req := engine.Request{Messages: []engine.Message{{Role: "user", Text: "Hello"}}}
for chunk, err := range model.Generate(ctx, req) {
    if err != nil {
        return err
    }
    fmt.Print(chunk.Text)
}
```

Import `github.com/adrianliechti/wingman-engine` as `engine`. The iterator runs synchronously. Breaking the loop releases the generation slot. Each engine serializes requests. It continues an exact extension of the cached sequence and replays a changed prefix to rebuild the recurrent state. See [images and video](#images-and-video) for mixed content. Continuous batching and paged attention are outside this implementation.

For [multiple conversations](#prompt-reuse), set `Options.SessionCacheBytes` when opening the model (for example, `1 << 30` for 1 GiB). Set `req.Cache.Key` to the conversation ID on each request. With caching enabled, the terminal chunk reports the cost of retaining the current session in `SessionBytes`. Use `CachedTokens` to check how much of the prompt was reused.

Use `model.Task()` to select the operation for a loaded checkpoint. It returns `"embed"`, `"rerank"`, `"decide"`, `"speech"`, `"transcribe"` or `"generate"`. Each method accepts a context for cancellation. Use `errors.Is(err, engine.ErrInvalidRequest)` to detect invalid inputs and calls to the wrong operation.

### Speech in Go

`Synthesize` accepts an optional `Reference` of normalized mono 24 kHz samples. The Go API uses greedy speech codes by default. Set `ModelSampling: true` for the CLI preset. The result includes `Samples`, `SampleRate` and `Watermarked` and can be encoded with `WAV()` or `PCM()`.

```go
speaker, err := engine.Open("chatterbox-turbo", engine.Options{Backend: "cpu"})
if err != nil {
    return err
}
speech, err := speaker.Synthesize(ctx, engine.SpeechRequest{
    Input: "The train to Paris leaves at nine.", ModelSampling: true, Seed: 42,
})
speaker.Close()
if err != nil {
    return err
}

listener, err := engine.Open("whisper-large-v3-turbo", engine.Options{Backend: "cpu"})
if err != nil {
    return err
}
defer listener.Close()
const rate = engine.TranscriptionSampleRate
samples, err := engine.DecodeWAV(speech.WAV(), rate, 60*rate)
if err != nil {
    return err
}
transcript, err := listener.Transcribe(ctx, engine.TranscribeRequest{
    Audio: samples, Timestamps: true,
})
if err != nil {
    return err
}
fmt.Println(transcript.Language, transcript.Text)
```

`Transcribe` accepts normalized mono 16 kHz samples directly. The last argument to `DecodeWAV` caps the number of output samples. Reuse each open engine to keep its weights resident across requests.

### Jina in Go

```go
model, err := engine.Open("jina-embeddings-v5.1-omni-small", engine.Options{Backend: "cpu"})
if err != nil {
    return err
}
defer model.Close()
out, err := model.Embed(ctx, engine.EmbedRequest{
    Inputs: []engine.EmbeddingInput{{Text: "Where is Bern?"}},
    Task: "retrieval", PromptName: "query", Dimensions: 256,
})
if err != nil {
    return err
}
fmt.Println(out.Embeddings[0])
```

With `jina-reranker-v3.5` open, pass the query and the complete list of candidate documents together.

```go
ranked, err := model.Rerank(ctx, engine.RerankRequest{
    Query: "Where is Bern?", TopN: 1,
    Documents: []string{"Paris is in France.", "Bern is in Switzerland."},
})
if err != nil {
    return err
}
fmt.Println(ranked.Results[0].Index, ranked.Results[0].RelevanceScore)
```

With `jina-decision-v1` open, ask one or more questions about the same state. Use `json.RawMessage` for ordered choice criteria or decode the [CLI input](#jina) into an `engine.DecisionRequest` with `encoding/json`. Option order controls the assignment of marker tokens. Go maps are encoded in sorted key order.

```go
result, err := model.Decide(ctx, engine.DecisionRequest{
    State: "Customers cannot publish.",
    Questions: map[string]engine.DecisionQuestion{
        "team": {Type: "choice", Criteria: json.RawMessage(`{"support":"Technical failures","billing":"Invoices"}`)},
        "blocked": {Type: "noul", Instructions: "Is publishing blocked?"},
    },
})
if err != nil {
    return err
}
fmt.Println(result.Answers["team"].Choice, *result.Answers["blocked"].Noul)
```
