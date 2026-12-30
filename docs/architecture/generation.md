# Sampling and speculative decoding

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

The engine renders the prompt, runs prefill and then draws tokens until a stop condition or the generation limit. The request can select a sampling policy and a predictor independently.

[Prompt formats](#prompt-formats) · [Sampling and reasoning effort](#sampling-and-reasoning-effort) · [Speculative decoding](#speculative-decoding) · [GPU sampling and CUDA graphs](#gpu-sampling-and-cuda-graphs)

## Prompt formats

The [Gemma](../../pkg/model/gemma), [Qwen](../../pkg/model/qwen), [Muse](../../pkg/model/muse), [Mistral](../../pkg/model/mistral) and [Inkling](../../pkg/model/inkling) packages implement model-specific text rendering and tokenization in Go. Qwen, Muse and Inkling include the downloaded Jinja templates as references. [Golden tests](../../template_test.go) check supported text examples. The runtime does not interpret arbitrary Jinja templates. Mistral uses Tekken v15 control tokens.

The Go API accepts `Request.Tools`, assistant `Message.ToolCalls` and named tool results. Muse uses ATEM messages and Inkling uses named JSON invocations. Qwen4 uses [function and parameter tags](../../pkg/model/qwen/render.go) for assistant calls and a separate tool message for each result. Mistral uses [Tekken control tokens](../../pkg/model/mistral/tokenizer.go) for available tools, calls, arguments and results, following the [ds4 Mistral renderer](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_server.c#L3597-L3667). The engine emits native Gemma, Muse, Inkling and Mistral calls in `Chunk.ToolCall`. The [server decoder](../../server/local/decode.go) also handles Qwen4 function tags and JSON inside `<tool_call>`. The server validates tool names and arguments. Only the client runs tools.

## Sampling and reasoning effort

Greedy decoding is the default. Use `-model-sampling` on the CLI or server, or set `Request.ModelSampling` in Go, to use a preset. These values are defined in [sampling.go](../../sampling.go) for the pinned snapshots. No extra files are needed.

For manual sampling, omit `-model-sampling` and set `-temperature` with optional `-top-p`, `-top-k`, `-min-p` and `-presence-penalty`. The penalty applies once per distinct generated token. `-seed` controls the random draws. A verification step samples from the target distribution in token order.

For chat, `-reasoning-effort` or `Request.ReasoningEffort` overrides `-thinking` or `Request.Thinking` (high). The default is `off`. Raw prompts skip the template. Private tokens count toward the output limit.

See the model guides for preset values and reasoning levels. [Qwen4](../models/qwen-4.md#sampling-and-reasoning) · [Gemma 4](../models/gemma-4.md#sampling-and-reasoning) · [Muse Glimmer 1.5 30B](../models/muse-glimmer-1.5.md#sampling-and-reasoning) · [Mistral 5 Nano Preview](../models/mistral-5.md#sampling-and-reasoning) · [Inkling-2-Mini](../models/inkling-2.md#sampling-and-reasoning).

## Speculative decoding

On Metal and CUDA, speculative decoding is optional. The Qwen4, Mistral 5 and Inkling snapshots include a predictor. Each Muse variant has a separate DFlash-2 assistant. The CPU reference supports ordinary decoding.

The predictor proposes tokens. The main model checks the block, samples from its own full vocabulary and keeps the matching prefix. At a mismatch it emits its own token and discards the remaining guesses. Accepted tokens and the correction are streamed in order. Only committed positions consume random draws. Small differences in floating-point reductions can change a close decision.

### Qwen4 and Mistral 5 MTP

Add `-mtp` to a GPU run or server command. Both Qwen4 and [Mistral 5](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/MISTRAL5.md) ship their predictor in the target checkpoint. Both default to one guess. Qwen4 also accepts `-draft-tokens 2` or `3`. It feeds the predictor’s four residual streams into the next prediction and restores the recurrent and n-gram history at the accepted token. See [llama.cpp’s Qwen4 predictor](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp#L644-L655). Mistral supports one guess. As in [ds4's Qwen4 proposal policy](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/docs/QWEN4_35B.md#generation-with-mtp), the predictor can score the first 98,304 vocabulary rows for common text. Two uncommon text tokens in the last 32 restore the full proposal vocabulary.

See [Qwen4](../models/qwen-4.md#multi-token-prediction) and [Mistral 5](../models/mistral-5.md#multi-token-prediction) for commands. The [Inkling](../models/inkling-2.md#inkling-dspark) predictor uses DSpark. [Muse Glimmer](../models/muse-glimmer-1.5.md#muse-dflash-2) uses an external DFlash-2 assistant and can verify several branches at once.

## GPU sampling and CUDA graphs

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
