# Embed the core in Go

[Wingman Engine](../README.md) · [Models](../README.md#supported-models) · [Architecture](../README.md#architecture)

Import `github.com/adrianliechti/wingman-engine` as `engine`. See [setup](setup.md) for installing a checkpoint.

[Download a model](#download-a-model) · [Embed photos](#embed-photos) · [Text generation](#text-generation) · [Speech in Go](#speech-in-go) · [More examples](#more-examples)

## Download a model

With Go 1.25 or newer, call `engine.Download` from a worker and forward progress to the UI. It accepts a [pinned repository](../pkg/download/manifests) or its short name. It returns the absolute directory to pass to `engine.Open`.

```go
path, err := engine.Download(ctx, "mistralai/Mistral-Multimodal-Embed-1B", engine.DownloadOptions{
    Progress: func(written, total int64) {
        fmt.Printf("%d of %d bytes\n", written, total)
    },
})
if err != nil {
    return err
}
```

Cancel the context to pause. To resume, call `Download` with a fresh context, the same name and the same models directory, even after restarting the app. Set `DownloadOptions.Dir` to override the [shared models directory](setup.md#shared-model-directory). The installer keeps partial files in a hidden directory, verifies SHA-256 digests and publishes the completed folder atomically. Repeating the call verifies an existing installation. Use `Open` directly for ordinary startup.

The optional progress callback receives serialized byte counts, including verified cache files and resumed data. The final count equals the total only after success. The installer uses the Hugging Face Hub cache, honors `HF_HUB_OFFLINE=1` and supports `HF_TOKEN` for gated repositories. Apps that need a catalog and background transfers can use [`download.New`](../pkg/download/manager.go) from `github.com/adrianliechti/wingman-engine/pkg/download`.

## Embed photos

Open the model once and reuse the handle. Set `IdleTimeout` to release model memory after a quiet period. The next request automatically reloads the local snapshot. The timeout starts at open and resets when the last request finishes, including any streaming iterator. In-memory sessions are released on unload. Zero keeps the model loaded until `Close`, which permanently closes the handle.

For example, given the `path` above and a nonempty slice of decoded `image.Image` values called `photos`, pass one input per photo.

```go
model, err := engine.Open(path, engine.Options{
    Backend: "metal", IdleTimeout: 5 * time.Minute,
})
if err != nil {
    return err
}
defer model.Close()

inputs := make([]engine.EmbeddingInput, len(photos))
for i, photo := range photos {
    inputs[i].Image = photo
}
out, err := model.Embed(ctx, engine.EmbedRequest{Inputs: inputs})
if err != nil {
    return err
}
for i, vector := range out.Embeddings {
    fmt.Printf("photo %d has %d dimensions\n", i, len(vector))
}
```

Use `"cuda"` for a CUDA build or `"cpu"` for CPU inference. Mistral and Jina batch compatible photos within a single `Embed` call and return one vector per input, in order. Keep still images together and send a few at a time to limit decoded image memory. For a video, pass frames in one `EmbeddingInput.Video` to get a single vector for the clip.

## Text generation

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

The iterator runs synchronously. Breaking the loop releases its generation slot. By default, one generation runs at a time. Set `Options.Parallel` to allow [concurrent generations](architecture/serving.md#concurrent-generation). On Metal and CUDA, eligible requests can share a decode batch. Enable `Options.PagedKV` to [allocate KV memory as needed](architecture/kv-cache.md#paged-kv-memory).

For [multiple conversations](architecture/kv-cache.md#prompt-reuse), set `Options.SessionCacheBytes` when opening the model (for example, `1 << 30` for 1 GiB). Set `req.Cache.Key` to the conversation ID on each request. With caching enabled, the terminal chunk reports the cost of retaining the current session in `SessionBytes`. Use `CachedTokens` to check how much of the prompt was reused.

Use `model.Task()` to select the operation for a loaded checkpoint. It returns `"embed"`, `"rerank"`, `"decide"`, `"speech"`, `"transcribe"` or `"generate"`. Each method accepts a context for cancellation. Use `errors.Is(err, engine.ErrInvalidRequest)` to detect invalid inputs and calls to the wrong operation.

For video embeddings, pass the source frame count to `model.VideoFrameIndices(total)`. Decode the returned zero-based indices in order, including repeats, and pass the images in `engine.EmbeddingInput{Video: frames}`. You can skip this step if you already have sampled frames.

See [prompt formats](architecture/generation.md#prompt-formats) for tool calls, [sampling](architecture/generation.md#sampling-and-reasoning-effort) for generation options and [images and video](architecture/vision.md#go-and-http) for multimodal messages.

## Speech in Go

`Synthesize` produces mono 24 kHz samples. Use `WAV()` to include a header or `PCM()` for raw data. To begin playback before generation finishes, iterate over `SynthesizeStream(ctx, req)` and write each chunk's `PCM()` in order. Each chunk carries 400 ms of speech, except for a potentially shorter final chunk.

```go
speaker, err := engine.Open("Voxtral-4B-TTS-2603", engine.Options{Backend: "cpu"})
if err != nil {
    return err
}
speech, err := speaker.Synthesize(ctx, engine.SpeechRequest{
    Input: "The train to Paris leaves at nine.", Voice: "casual_male", Seed: 42,
})
speaker.Close()
if err != nil {
    return err
}

listener, err := engine.Open("Voxtral-Mini-4B-Realtime-2602", engine.Options{Backend: "cpu"})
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
fmt.Println(transcript.Text)
```

Both recognizers accept normalized mono 16 kHz samples. The last argument to `DecodeWAV` caps the number of output samples. Reuse the open engine across requests to keep its weights resident.

When `listener.StreamsTranscription()` is true, use `TranscribeStream` with an `iter.Seq2[[]float32, error]` that yields live samples in any chunk size. The input iterator should stop on cancellation. A complete recording can use the same output path with `Audio: samples` and a nil iterator.

```go
req := engine.TranscribeRequest{DelayMS: 480}
for delta, err := range listener.TranscribeStream(ctx, req, chunks) {
    if err != nil {
        return err
    }
    fmt.Print(delta)
}
```

## More examples

[Jina embeddings](models/jina-embeddings-v5.1.md#go-api) · [Reranking](models/jina-reranker-v3.5.md#go-api) · [Decisions](models/jina-decision-v1.md#go-api) · [Mistral embeddings](models/mistral-multimodal-embed.md) · [Image generation](models/qwen-image-2.1.md) · [HTTP server](server.md)
