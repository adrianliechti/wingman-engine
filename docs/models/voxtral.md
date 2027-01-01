# Voxtral

[All models](../../README.md#supported-models) · [Setup](../setup.md) · [Server](../server.md) · [Go API](../go.md) · [Benchmark methods](../benchmarks.md)

CPU, Metal and CUDA run these checkpoints locally. Task selects the appropriate command and source weights (`BITS=0`).

[Voxtral 4B TTS](#voxtral-4b-tts) · [Voxtral Mini 4B Realtime](#voxtral-mini-4b-realtime) · [Recording formats](#recording-formats) · [Verification and APIs](#verification-and-apis)

| Checkpoint | Command | Audio | Download |
| --- | --- | --- | ---: |
| [mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) | `speech` | Text to mono 24 kHz speech in 20 preset voices | 8.04 GB |
| [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | `transcribe` | Streaming multilingual transcription from mono 16 kHz audio | 8.87 GB |

## Voxtral 4B TTS

```sh
task run REPO=mistralai/Voxtral-4B-TTS-2603 BACKEND=metal \
  PROMPT='The train to Paris leaves at nine.' -- -voice casual_male -output /tmp/train.wav
```

**Voxtral TTS** is the default `speech` model. The [weights and voices](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603#license) are licensed under **CC BY-NC 4.0**. Use `task inspect REPO=mistralai/Voxtral-4B-TTS-2603` to list the presets under `Voices`. The default is `casual_male`. The [manifest](../../pkg/download/manifests/voxtral-tts-files.txt) includes a separate embedding for each voice. The engine reads the tensor data directly. The speech API takes a preset name and has no recording-based voice cloning or watermarking.

`-seed` controls acoustic noise. `-guidance` sets the acoustic guidance scale (default 1.2). `-max-tokens` limits output to at most 2,048 frames of 80 ms each. The text, voice, control tokens and output budget must fit the 4,096-token context. Use `-output -` for WAV on stdout or `-pcm` to receive raw mono 24 kHz signed little-endian PCM16 as it is generated.

## Voxtral Mini 4B Realtime

To transcribe the recording produced by the TTS example, run the following command.

```sh
task run REPO=mistralai/Voxtral-Mini-4B-Realtime-2602 BACKEND=metal -- \
  -input /tmp/train.wav -stream -delay-ms 480
```

**Voxtral Realtime** detects language automatically. It accepts speech as input and returns text. Set `-delay-ms` to a multiple of 80 from 80 through 1200, or 2400. The [pinned processor](../../pkg/download/manifests/voxtral-realtime-files.txt) defaults to 480 ms. This is the model's transcription delay. Actual latency also depends on processing speed. Use `-stream` for incremental text from a recording or `-pcm` to read live mono 16 kHz signed little-endian PCM16 from stdin. Closing stdin flushes the last words.

```sh
ffmpeg -v error -i recording.flac -ac 1 -ar 16000 -f s16le - | \
  bin/wingman transcribe -model Voxtral-Mini-4B-Realtime-2602 -backend metal -pcm
```

## Recording formats

Voxtral Realtime and [Whisper](whisper-large-v3-turbo.md) accept a recording with `-input FILE` or `-input -` for stdin. The CLI mixes channels and resamples WAV in Go. Compressed input requires FFmpeg on `PATH`. Recordings are limited to 256 MiB and one hour. Plain text is the default. Use `-json` for duration and text, plus the language for Whisper. `-timestamps` includes segment times in seconds. Both JSON options require a complete recording.

Voxtral estimates segment starts from word markers at 80 ms resolution. A segment ends by the next marker or the time the model emitted its last text, whichever comes first. For buffered audio, the decoder can check consecutive padding predictions together during a pause. Live input never waits for a batch to fill.

## Verification and APIs

Use `task verify REPO=...` to check a download and `task test-model REPO=... BACKEND=...` to check inference. See [speech HTTP requests](../server.md#speech-http-requests) and [speech in Go](../go.md#speech-in-go).

See [live audio over WebSocket](../server.md#live-audio-over-websocket) for the streaming protocol.
