# Mistral Multimodal Embed

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

[mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (Clipstral) maps multilingual text, images and videos into the same space. The [download](../../pkg/download/manifests/mistral-multimodal-embed-files.txt) is 2.50 GB. CPU, Metal and CUDA use the original weights (`BITS=0`). Compare the returned unit vectors with a dot product to get cosine similarity.

[CLI and server](#cli-and-server) · [HTTP API](#http-api) · [Go API](#go-api)

## CLI and server

```sh
task run REPO=mistralai/Mistral-Multimodal-Embed-1B BACKEND=metal -- \
  -input 'A train at the station' -image platform.jpg -video arrival.mp4
task server REPO=mistralai/Mistral-Multimodal-Embed-1B NAME=clipstral BACKEND=cuda
```

## HTTP API

```sh
curl -fSs http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"clipstral","input":["A train at the station","Ein Zug am Bahnhof"]}'
```

Each input yields a separate 1,024-dimensional vector in request order. Use a string, an `{"image":"data:image/png;base64,…"}` object or a `{"video":[…]}` array of image data URLs. The CLI uses FFmpeg to sample 16 evenly spaced frames. The HTTP and Go APIs accept pre-sampled frames of equal size in chronological order. Image preprocessing targets a 448-pixel long edge for stills and 224 pixels for video, then rounds to complete patch groups.

## Go API

For photo indexing, [pass several stills in one request](../go.md#embed-photos). The encoder groups adjacent photos by patch count and keeps attention, pooling and normalization separate for each photo. Different aspect ratios can share a batch. The context limit applies to each input.

In Go, call `Embed` with one of `Text`, `Image` or `Video` per `EmbeddingInput`. The text encoder has no fixed context length. Set `Options.Context` (or `-context`) to truncate text and reject larger media inputs. Audio, PDFs, fused inputs, task adapters, prompt names and smaller output dimensions are available with [Jina embeddings](jina-embeddings-v5.1.md).

## Photo throughput

Compare four separate calls with a single four-photo request on an installed checkpoint. Each timed iteration starts with four decoded 4,032 × 3,024 YCbCr images and includes resizing and embedding. Model loading, file reads and JPEG decoding are outside the timed loop.

```sh
WINGMAN_TEST_MODEL=Mistral-Multimodal-Embed-1B WINGMAN_TEST_GPU=metal \
  go test -run '^$' -bench '^BenchmarkClipstralPhotos$' -benchtime=5x .
```
