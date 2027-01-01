# Whisper Large v3 Turbo

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

CPU, Metal and CUDA run Whisper locally. Task selects the appropriate command and source weights (`BITS=0`).

[Transcribe a recording](#transcribe-a-recording) · [Recording formats](#recording-formats) · [Verification and APIs](#verification-and-apis)

| Checkpoint | Command | Audio | Download |
| --- | --- | --- | ---: |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | `transcribe` | Multilingual transcription with optional language and prior text | 1.62 GB |

## Transcribe a recording

Use a local WAV file or [generate a sample with Voxtral TTS](voxtral.md#voxtral-4b-tts).

```sh
task run REPO=openai/whisper-large-v3-turbo BACKEND=metal -- \
  -input /tmp/train.wav -language en -timestamps
```

**[Whisper](../../pkg/download/manifests/whisper-large-v3-turbo-files.txt)** is the default `transcribe` model. It detects language automatically or accepts a language code such as `-language de`. Use `-prompt` for prior transcript context or spellings of names. Whisper uses greedy decoding in 30-second windows, revisiting unfinished segments at the next window.

## Recording formats

Whisper and [Voxtral Realtime](voxtral.md#voxtral-mini-4b-realtime) accept a recording with `-input FILE` or `-input -` for stdin. The CLI mixes channels and resamples WAV in Go. Compressed input requires FFmpeg on `PATH`. Recordings are limited to 256 MiB and one hour. Plain text is the default. Use `-json` for duration and text, plus the language for Whisper. `-timestamps` includes segment times in seconds. Both JSON options require a complete recording.

## Verification and APIs

Use `task verify REPO=...` to check a download and `task test-model REPO=... BACKEND=...` to check inference. See [speech HTTP requests](../server.md#speech-http-requests) and [speech in Go](../go.md#speech-in-go).
