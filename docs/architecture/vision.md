# Images and video

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

Run `bin/wingman inspect -model NAME` to check the `Image` and `Video` fields for a local snapshot. The encoder and projector are in the original safetensors. Text requests only read their headers.

[Supported inputs](#supported-inputs) · [CLI](#cli) · [Go and HTTP](#go-and-http) · [Encoder execution](#encoder-execution)

## Supported inputs

| Checkpoint | Image input | Video input |
| --- | --- | --- |
| Gemma 4 26B A4B and 31B | Yes, up to 280 visual tokens | Yes, up to 70 tokens per frame |
| Jina embeddings v5.1 Omni Small | Yes | Yes |
| [Mistral Multimodal Embed](../models/mistral-multimodal-embed.md) | Yes | Yes |
| Qwen4-35B-A3B | Yes, up to 1,024 visual tokens | Yes |
| Muse Glimmer INT4 and NVFP4 | Yes, up to 4,096 visual tokens | Yes |
| Mistral 5 Nano Preview | Yes, up to 1,540 pixels per side after resizing | No |
| Inkling-2-Mini | Yes, padded to a 40-pixel grid | No |
| Tiny demo | No | No |

## CLI

Pass local files in the order they should appear before the question. The CLI accepts PNG, JPEG and GIF (first frame) with `-image`. For chat, `-video` uses FFmpeg to sample at two frames per second and fit each frame into 672 × 672 pixels. Gemma 4 selects up to 32 evenly spaced frames. [Jina embeddings](../models/jina-embeddings-v5.1.md) and [Mistral Multimodal Embed](../models/mistral-multimodal-embed.md) each have their own frame sampling rules.

```sh
bin/wingman run -backend metal -image screenshot.png -prompt 'Read the error message.'
bin/wingman run -backend metal -image before.jpg -image after.jpg -prompt 'What changed?'
bin/wingman run -backend metal -context 8192 -video clip.mp4 -prompt 'Describe what happens in order.'
```

## Go and HTTP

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

For generation, `Part.FPS` describes the supplied frames and defaults to 2. [Jina embeddings](../models/jina-embeddings-v5.1.md) default to 24 fps when the sample rate is missing. Qwen4 and Muse encode pairs of frames, repeat an odd final frame and insert timestamps. Each pair costs up to 256 visual tokens plus delimiters and time. A clip can have up to 600 sampled frames. The CLI limits all decoded attachments together to about 134 million pixels. Choose a context large enough for the visual tokens, text and reply. A prompt that fills the context fails before the encoder runs.

The OpenAI server accepts still images via `image_url` in Chat Completions and `input_image` in Responses. Use a base64 data URL such as `data:image/png;base64,...` within the server's 4 MiB request limit. Use the CLI or Go API for video.

## Encoder execution

The [encoder](../../internal/vision) uses the same backend as the language model. Select `-backend metal` or `-backend cuda` to run patch projection, attention, feed-forward layers and the final vision projector on the GPU. This applies to still images and sampled video frames. The CPU handles decoding, resizing, patch layout, normalization, rotary positions and attention heads wider than 128 channels. The CPU backend uses Accelerate on macOS with cgo and portable Go elsewhere. On an M4, Accelerate can be faster than Metal for small images.

The GPU attention kernel adapts [ds4's Qwen vision attention](https://github.com/antirez/ds4/blob/main/metal/qwen4_vision.metal) to a shared Metal and CUDA implementation. It keeps frames and attention windows separate. Matrix kernels cover the head widths of the supported encoders: Metal shares each tile of keys and values between up to 64 queries, and CUDA uses tensor cores with two BF16 planes per operand. Other shapes use the four-query kernel. Intermediate activations stay on the GPU between encoder layers. A matching cached prompt skips encoding its cached frames. Changing pixels or their positions invalidates the saved prefix. For an explicit cache boundary inside a message with parts, use the one-based `CacheControl.ThroughPart` with `ThroughMessage`.

The Qwen4 spatial positions and Mistral image row separators follow the layouts in [ds4](https://github.com/antirez/ds4/blob/main/ds4.c). The [Qwen4 processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/processing_qwen4.py) and [Muse processor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/processing_muse_glimmer.py) specify how to mark video frames and timestamps.
