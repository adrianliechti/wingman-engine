# Qwen-Image 2.1

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Use `wingman image` for generation. The default model is [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (32.45 GB). The download preserves the Diffusers directories. If you already have the snapshot, pass its path with `-model`.

[Turbo](#turbo) · [Standard and Turbo settings](#standard-and-turbo-settings) · [Weight precision](#weight-precision) · [Go API](#go-api) · [HTTP API](#http-api)

## Turbo

```sh
task download REPO=Qwen/Qwen-Image-2.1-Turbo
task verify REPO=Qwen/Qwen-Image-2.1-Turbo
task gpu
bin/wingman image -backend metal -seed 42 -width 256 -height 256 -output apple.png \
  -prompt 'A single bright red apple with a green leaf, centered on a white background, studio photograph.'
```

## Standard and Turbo settings

Turbo uses the eight noise levels in `model_index.json`. For [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (33.13 GB), download with `REPO=Qwen/Qwen-Image-2.1` and pass `-model Qwen-Image-2.1`. Its resolution-dependent schedule defaults to 40 steps. Only the original model accepts a different step count. The [Qwen examples](https://github.com/QwenLM/Qwen-Image-2.1#quick-start) include prompts for transparent backgrounds. Wingman preserves the alpha channel. Image editing is unsupported.

The CLI defaults to 512 × 512 and writes `image.png`. Both dimensions must be multiples of 32 with at most 4,096 pixels per side and 5,242,880 pixels total. The decoder blends overlapping tiles above 512 pixels. Use `inspect` to check `ImageGeneration` and `task test-model REPO=Qwen/Qwen-Image-2.1-Turbo` to generate a small test image in memory.

On Linux with NVIDIA CUDA, build with `task gpu BACKEND=cuda` and pass `-backend cuda`. The CLI and Go API default to `cpu`, which uses Accelerate on macOS with cgo. Pure Go builds are slower. The server uses the backend passed at startup. `task server` selects Metal on macOS and CUDA on Linux.

The [Go implementation](../../internal/qwenimage) caches the prompt keys and values for all steps. Both GPU backends run the text and diffusion projections, attention, gated feed-forward layers and decoder convolutions. For grids up to 4,096 latent patches (1,024 × 1,024 pixels), the transformer also keeps intermediate activations on the GPU between layers. Larger grids use smaller projection batches. On Apple silicon, large matrix products use Metal Performance Shaders with FP32 activations and FP16 or FP32 weights. The CPU handles tokenization, the sampling schedule, decoder spatial attention and PNG encoding. A seed controls the starting noise. Floating-point differences between backends can change pixel values.

## Weight precision

Use the original Diffusers files for all precision settings. To reduce GPU memory use, add `-bits 8` or `-bits 4` to `wingman image`. The GPU packs eligible diffusion matrices during loading and caches them within a device memory budget. The text encoder, decoder and small projections retain their source weights. The numbers below count only the eligible Turbo matrices, including their scales and offsets. The download size stays the same.

| CLI option | Diffusion matrix storage | Format |
| --- | ---: | --- |
| `-bits 0` (default) | 14.23 GB | Source BF16 |
| `-bits 8` | 8.00 GB | Affine INT8, groups of 64 |
| `-bits 4` | 4.45 GB | Affine INT4, groups of 32 |

Quantization can change the composition, especially at 4 bits. It may also add time when the source matrices already fit in memory. Use `ImageRequest.Bits` in Go or `-image-bits` on the server, for example `task server REPO=Qwen/Qwen-Image-2.1-Turbo NAME=turbo -- -image-bits 8`. The server's `-bits` setting applies to language models.

## Go API

This example writes the generated image to an `io.Writer` named `w`. Use [the engine import](../go.md) and the standard `image/png` package.

```go
img, err := engine.GenerateImage(ctx, engine.DefaultImageModel, engine.ImageRequest{
    Backend: "metal",
    Prompt: "A watercolor of a red biplane over the Swiss Alps",
    Width: 512, Height: 512, Seed: 42,
})
if err != nil {
    return err
}
return png.Encode(w, img)
```

## HTTP API

The [server](../server.md#wingman-server) exposes one image model at a time and returns a base64-encoded PNG. Start it with `task server REPO=Qwen/Qwen-Image-2.1-Turbo NAME=turbo`, then run this request in another shell.

```sh
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"turbo","prompt":"A watercolor fox","resolution":"0.5K","aspect_ratio":"1:1"}' \
  | jq -r '.data[0].b64_json' | base64 -d > fox.png
```

Wingman uses `size` or `aspect_ratio` for proportions and `resolution` for the approximate pixel count of a square image (`0.5K`, `1K` or `2K`). The server rounds each dimension to the nearest 32 pixels and picks a fresh seed per request. Use the CLI or Go API to specify exact dimensions and a seed.
