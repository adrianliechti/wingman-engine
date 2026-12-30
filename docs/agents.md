# Coding agents

[Wingman Engine](../README.md) · [Models](../README.md#supported-models) · [Architecture](../README.md#architecture)

**Start with Qwen4.** With 17 tools and 125,975 uncached tokens, Qwen4 returned the complete `read(paths.go)` call in **2m 32s on the M4 Max** and **52s on the Spark**. At 257,047 tokens it took **5m 21s** and **2m 02s**. These are [medians from a ready server](models/qwen-4.md#128k-and-256k-coding-on-the-m4-max-and-spark) using INT8 KV on the Mac and FP32 KV on the Spark.

[Connect the agent](#connect-the-agent) · [Coding agent measurements](#coding-agent-measurements) · [Coding agent comparison](#coding-agent-comparison) · [Replaying a tool call](#replaying-a-tool-call)

## Connect the agent

Keep the server running so tool results can reuse the prompt. The input, tool calls, results and replies share the context window. Packing weights on disk saves conversion time across restarts. Conversation state lives in the running engine. See [model startup](benchmarks.md#model-startup), the [short coding comparison](#coding-agent-comparison), [how to repeat the benchmark](models/qwen-4.md#repeat-the-first-tool-call) and [time to first token on the Air](models/qwen-4.md#time-to-first-token-on-the-m4-air).

1. Start one server from the [Qwen4](models/qwen-4.md), [Muse](models/muse-glimmer-1.5.md#muse-glimmer-15-30b), [Mistral](models/mistral-5.md#mistral-5-nano-preview) or [Inkling](models/inkling-2.md#inkling-2-mini) section. On the Spark, first set the [environment](setup.md#spark-environment).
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

For an interactive session, use `wingman --model qwen4-35b-a3b --effort none` with the same environment. Keep the tool list, instructions and earlier messages stable. Send the full history in order. The engine checks matching tokens even without a cache key. A different conversation can evict the current one. See [prompt reuse](architecture/kv-cache.md#prompt-reuse) and [the measured tool exchange](#coding-agent-measurements).

## Coding agent measurements

For the current 17-tool request, see the [model comparison](#coding-agent-comparison), [128K and 256K timings](models/qwen-4.md#128k-and-256k-coding-on-the-m4-max-and-spark) and [replay commands](models/qwen-4.md#repeat-the-first-tool-call).

In an earlier test, we replayed the same Wingman Agent request through `/v1/responses` with 17 tools, five project files, greedy decoding, effort `none` and up to 1,536 output tokens per turn. Each server had an empty prompt cache and a 131,072-token capacity. We checked that the first turn called `read` once for `paths.go`. We returned the numbered file contents, then checked the answer about snapshot precedence and the packed weight cache. The harness ran no model-generated commands.

[Qwen4](models/qwen-4.md#five-project-files) · [Muse Glimmer](models/muse-glimmer-1.5.md#five-project-files) · [Mistral 5](models/mistral-5.md#five-project-files) · [Inkling](models/inkling-2.md#five-project-files)

Both Muse rows on the Spark and both Mac Qwen4 rows with groups of 64 report the median of three runs for each timing. Other rows show one run. On the Air we used INT8 KV for Qwen4 with 256-token batches for the default groups and 512-token batches for groups of 64. Both configurations produced the correct tool call and directory explanation. Reply lengths differed, so use the [fixed-length tests](models/qwen-4.md#qwen4-weight-precision-on-the-dgx-spark) to compare throughput.

The first timing measures the wait for a validated call. The second starts when the file goes back to the server. Every follow-up reused the entire initial prompt. Totals exclude server startup and reading the file. Tokenizers, private reasoning and answer lengths vary by model. See [Metal timings and a cached retry](models/qwen-4.md#128k-coding-agent-test-on-metal), [the full window on Metal](models/qwen-4.md#full-window-test-on-metal), [128K on the Spark](benchmarks.md#filling-a-128k-window) and [why the first call takes longer](models/qwen-4.md#why-the-first-tool-call-takes-longer).

## Coding agent comparison

We replayed a Wingman Agent `5daff527` request with 17 tools and the complete `engine.go`, `internal/checkpoint/weight.go` and `prefix.go` from `8a52127`. The question asked for one read of `paths.go`, the snapshot and packed-weight directories and the exact INT4 cache layout. The client checked the path and returned the numbered file. It never ran model-generated commands.

Each time is a median of three replays per build, alternating the order. Each replay started a fresh server with a 131,072-token window and an empty prompt cache. We used greedy decoding, reasoning effort set to none and a 768-token limit per turn. Tokenizers and reply lengths differ.

**Prior tool** uses `0748d89`. **Tool** measures [the updated engine](benchmarks.md#fixed-input-prefill) at `9c329ef` from submission to the complete call. **Text** measures the wait for visible text after submitting the file. **Both** includes both completed responses. Times exclude server startup.

[Qwen4](models/qwen-4.md#coding-with-17-tools) · [Muse Glimmer](models/muse-glimmer-1.5.md#coding-with-17-tools) · [Mistral 5](models/mistral-5.md#coding-with-17-tools) · [Inkling](models/inkling-2.md#coding-with-17-tools)

Qwen4 used INT4 weights with 64-value expert groups and INT8 KV on the Max or FP32 KV on the Spark. All other models used FP32 KV. Mistral kept its MXFP4 experts with INT8 dense weights. Each Muse Glimmer 1.5 30B checkpoint used its matching DFlash-2 assistant. On CUDA, Qwen4 and Mistral enabled FP16 prefill, Muse INT4 enabled INT24 decode, and Inkling enabled FP16 and FP4.

All 72 replays returned `affine-q4-bf16-ls-v3`. Within each row, all six answers and their retries matched byte for byte. Small timing differences may reflect run-to-run variation. See the [128K and 256K coding measurements](models/qwen-4.md#128k-and-256k-coding-on-the-m4-max-and-spark) for longer first requests.

## Replaying a tool call

The Qwen4 guide includes a [128K replay](models/qwen-4.md#128k-coding-agent-test-on-metal), [128K and 256K measurements](models/qwen-4.md#128k-and-256k-coding-on-the-m4-max-and-spark), [reproduction commands](models/qwen-4.md#repeat-the-first-tool-call) and a [breakdown of latency](models/qwen-4.md#why-the-first-tool-call-takes-longer). For Muse, see the [16-tool replay on the M4 Max and GB10](models/muse-glimmer-1.5.md#coding-replay-on-the-m4-max-and-gb10), the [comparison on the Air](models/muse-glimmer-1.5.md#muse-on-the-air) and [DFlash-2](models/muse-glimmer-1.5.md#muse-dflash-2).

For repeated or edited requests, see [prompt reuse](architecture/kv-cache.md#prompt-reuse), [shared prefixes](architecture/kv-cache.md#sharing-prompts-across-conversations) and [editing a project prompt](benchmarks.md#editing-the-question-after-a-large-project-prompt).
