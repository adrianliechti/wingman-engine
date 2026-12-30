# Jina Embeddings v5.1 Omni Small

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

Run inference locally on CPU, Metal or CUDA. The checkpoint link includes the model card and license terms. The downloader preserves the task adapters under `adapters/`.

[CLI](#cli) · [HTTP API](#http-api) · [Go API](#go-api) · [CUDA benchmarks](#cuda-benchmarks) · [Verification](#verification)

| Checkpoint | Download | CLI | Go method | HTTP POST |
| --- | ---: | --- | --- | --- |
| [jina-embeddings-v5.1-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-small) | 4.28 GB | `embed` | `Embed` | `/v1/embeddings` |

## CLI

`task run` selects the command from the snapshot name. For a custom directory, pass both `REPO=jinaai/...` and `MODEL=/path/to/snapshot`, or use the corresponding `bin/wingman` subcommand with `-model /path/to/snapshot`. Use source weights (`Options.Bits = 0`).

```sh
task run REPO=jinaai/jina-embeddings-v5.1-omni-small BACKEND=metal -- \
  -input 'Where is Bern?' -prompt-name query -dimensions 256
bin/wingman embed -backend metal -input 'Swiss cities' -image bern.png -fuse
bin/wingman embed -backend metal -video tour.mp4 -audio guide.wav
bin/wingman embed -backend metal -pdf guide.pdf
```

Each `-input`, `-image`, `-video`, `-audio` or `-pdf` produces one vector. Add `-fuse` to embed the ordered inputs together. Select `-task retrieval` (default), `classification`, `clustering` or `text-matching`. Use `-prompt-name query` for searches and `document` (default) for indexed content and non-retrieval tasks. The engine takes the requested prefix of the 1,024-dimensional vector before L2 normalization. It truncates text-only prompts at the context limit (default 32,768 tokens) and rejects oversize media prompts.

The CLI uses FFmpeg (`ffprobe` and `ffmpeg`) to select up to 32 uniformly spaced frames from a local video and `ffmpeg` to decode audio. To include a video's soundtrack, pass the same file to `-video` and `-audio` with `-fuse`. PDF input uses Poppler's `pdftoppm` to render each page at 150 dpi. The pages share one context and produce a single embedding.

The Go and HTTP APIs use every supplied frame, up to 600. Set `FPS` to their sample rate. Omni assumes 24 fps if you omit it. Supply mono 16 kHz audio as `[]float32` (321 to 480,000 samples, up to 30 seconds). A single `EmbeddingInput` can hold text, image, video and audio in that order. Use `EmbeddingInput.Parts` for a different order or multiple images such as rendered pages.

## HTTP API

Start one checkpoint per server. Each exposes `/v1/models` and the operation listed in the table. Run the HTTP request in a second terminal.

```sh
task server REPO=jinaai/jina-embeddings-v5.1-omni-small NAME=omni BACKEND=metal LISTEN=127.0.0.1:8080
```

```sh
curl http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"omni","input":["Where is Bern?"],"task":"retrieval","prompt_name":"query","dimensions":256}'
```

Embeddings accept a single input or a batch. Each input can be a string or an object with `text`, `image` (base64 image data URL), `video` (array of image data URLs), `fps` and `audio` (mono 16 kHz samples). A nested array such as `"input":[["Caption",{"image":"data:image/png;base64,..."}]]` combines the parts into one vector. Use `encoding_format` of `float` or `base64`. The server limits requests to 4 MiB and reads inline data only.

## Go API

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

## CUDA benchmarks

For long text inputs on CUDA, set `WINGMAN_CUDA_FP16=1` to enable fused attention for embeddings and reranking. This path uses FP16 operands and FP32 accumulation on supported Tensor Cores. These DGX Spark measurements include model loading and one CLI request per run.

| Workload | Default | `WINGMAN_CUDA_FP16=1` | Difference from default |
| --- | ---: | ---: | --- |
| Omni classification, 32,768 tokens | 249.9 s | 23.7 s | Largest absolute change across 1,024 components was 0.000030 |

## Verification

Use `task verify REPO=jinaai/jina-embeddings-v5.1-omni-small` to check a download and `task test-model REPO=jinaai/jina-embeddings-v5.1-omni-small BACKEND=cpu` to check inference.
