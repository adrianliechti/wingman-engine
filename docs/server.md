# Wingman server

[Wingman Engine](../README.md) · [Models](../README.md#supported-models) · [Architecture](../README.md#architecture)

The short smoke tests here use a 4,096-token context on port 8080. For a long-lived server with a larger window, use the [coding agent commands](agents.md) on port 8081. The server binds to loopback without authentication.

[Start a server](#start-a-server) · [Structured output](#structured-output) · [Speech HTTP requests](#speech-http-requests) · [Other endpoints](#other-endpoints)

## Start a server

```sh
task server REPO=Qwen/Qwen4-35B-A3B NAME=qwen BACKEND=metal BITS=4 KV_BITS=32 CONTEXT=4096
```

For the Spark, use the same setup as the CLI. For example, serve Muse on loopback with the following command.

```sh
task server MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-INT4 NAME=muse BACKEND=cuda BITS=4 KV_BITS=32 CONTEXT=4096
```

The [server module](../server/go.mod) registers the [local provider](../server/local/completer.go) with `config.RegisterCompleter` and mounts Wingman's `server/openai` handler at `/v1`. Run these requests on the server host. Use `muse` as the model ID for the Spark example.

```sh
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32,"stream":true}'
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","input":"Hello!"}'
```

The provider maps text history, scoped instructions, stop strings, output limits, reasoning markers, function calls and results, finish reasons and token usage. It uses Wingman's protocol adapter for tools and strict JSON schema validation. The provider forwards reasoning effort to each [model template](architecture/generation.md#sampling-and-reasoning-effort). The server uses greedy sampling by default. Pass `-- -model-sampling` to `task server` to enable the model preset for every request. This Wingman completion interface has no per-request temperature field.

See [sampling and GPU execution](architecture/generation.md#gpu-sampling-and-cuda-graphs), [concurrent generation](architecture/serving.md), [metrics](architecture/serving.md#generation-metrics) and [prompt reuse](architecture/kv-cache.md#prompt-reuse) for server options.

## Structured output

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

## Speech HTTP requests

Start each server in a separate terminal. HTTP requests have a 25 MiB limit.

```sh
task server REPO=mistralai/Voxtral-4B-TTS-2603 NAME=tts BACKEND=metal LISTEN=127.0.0.1:8082
task server REPO=mistralai/Voxtral-Mini-4B-Realtime-2602 NAME=asr BACKEND=metal LISTEN=127.0.0.1:8083
```

```sh
curl -fSs http://127.0.0.1:8082/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts","input":"Good morning!","voice":"casual_female","response_format":"wav"}' \
  -o /tmp/greeting.wav

curl -fSs http://127.0.0.1:8083/v1/audio/transcriptions \
  -F model=asr -F file=@/tmp/greeting.wav -F response_format=verbose_json
```

Speech defaults to WAV. Set `response_format` to `pcm` to receive chunks of signed little-endian 16-bit mono audio at 24 kHz. Add `"stream_format":"sse"` for base64-encoded events. MP3, AAC, FLAC and Opus use FFmpeg after generation. Select a preset `voice` at normal speed without extra instructions.

Transcription accepts `json`, `text`, `verbose_json`, `srt` or `vtt`. For incremental Voxtral results from an uploaded file, send `-F stream=true` with `json` or `text`. To provide a `prompt` or `language`, run the transcription server with `REPO=openai/whisper-large-v3-turbo`.

### Live audio over WebSocket

With Voxtral Realtime, connect to `ws://127.0.0.1:8083/v1/realtime` for one recording. The server uses [vLLM's transcription event names](https://docs.vllm.ai/en/stable/serving/online_serving/speech_to_text/). After `session.created`, send these JSON messages, repeating the append event as audio arrives. Each `audio` value is standard base64 of mono 16 kHz signed little-endian PCM16. The example contains two silent samples.

```jsonl
{"type":"session.update","model":"asr","delay_ms":480}
{"type":"input_audio_buffer.commit"}
{"type":"input_audio_buffer.append","audio":"AAAAAA=="}
{"type":"input_audio_buffer.commit","final":true}
```

Read `transcription.delta` events while sending audio. Concatenate their `delta` strings in order. The final commit flushes the recognizer, which returns `transcription.done` with the complete `text` and closes the socket. Invalid input produces an `error` event. The optional `delay_ms` is a Wingman extension. Send whole samples and keep each JSON message within 1 MiB. The server limits a recording to one hour and stops waiting after 30 seconds without another message. One active recording occupies the engine until completion or disconnect.

## Other endpoints

[Jina embeddings](models/jina-embeddings-v5.1.md#http-api) · [Reranking](models/jina-reranker-v3.5.md#http-api) · [Decisions](models/jina-decision-v1.md#http-api) · [Mistral embeddings](models/mistral-multimodal-embed.md) · [Image generation](models/qwen-image-2.1.md#http-api) · [Images and video](architecture/vision.md#go-and-http)
