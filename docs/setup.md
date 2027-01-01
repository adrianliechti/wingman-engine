# Setup

[Wingman Engine](../README.md) · [Models](../README.md#supported-models) · [Architecture](../README.md#architecture)

Run the Mac examples from the project root with [Task](https://taskfile.dev/), Go 1.23+, curl and Xcode Command Line Tools. The [server module](../server/go.mod) requires Go 1.27.5 or later and pins both Wingman and the engine. Only this repository needs to be cloned.

[First run](#first-run) · [Download a checkpoint](#download-a-checkpoint) · [Shared model directory](#shared-model-directory) · [Spark environment](#spark-environment) · [Next steps](#next-steps)

## First run

For a first local check, `task demo` builds the GPU CLI and runs a tiny offline checkpoint. It should print `OK`. For an agent, start one of the [model servers](agents.md) and keep it running between tool calls.

```sh
task demo
bin/wingman models-dir
bin/wingman weights-dir
```

For a CPU-only build use `task cli`. Use `task gpu BACKEND=metal` on macOS or `task gpu BACKEND=cuda` on Linux with NVIDIA CUDA. The [native backends](architecture/backends.md) guide lists the compiler and driver requirements.

## Download a checkpoint

Go apps can [download a model with progress](go.md#download-a-model) using Go 1.25 or newer. The Go installer and shell script share the [pinned manifests](../pkg/download/manifests). The inference API still builds with Go 1.23.

`task run` and `task server` fetch missing files for `REPO` in the shared model directory. Use `MODEL=/path/to/snapshot` to load an existing directory. GPU builds require cgo. The core and CPU binaries also build with `CGO_ENABLED=0`.

```sh
task download       # resume Qwen4-35B-A3B in the shared model directory
task verify         # check SHA-256 hashes for all pinned files
task inspect        # validate tensor names and shapes, print memory estimates
task demo           # offline Qwen4 smoke test
task test-model     # pinned tokenizer example and a real 4-bit completion
task test-model MTP=1   # check the same reply with the built-in predictor
task test           # Go, portable kernel and Wingman server tests
```

The [download script](../scripts/download-model.sh) uses one pinned manifest per repository. For [Qwen4](../pkg/download/manifests/qwen4-files.txt) it fetches the 33 source shards, their index, the config, chat template and Qwen’s [compatibility tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main/tokenizer-compat). It resumes partial transfers and skips completed files of the expected size. The engine accepts `tokenizer.json` in the root or under `tokenizer-compat/`. It implements the text chat format directly and never executes downloaded code.

Set `REPO` to download another model. Use `MODEL=alias` to name the snapshot in the shared directory or `MODEL=./destination` to specify an exact path. `task verify` accepts the same arguments.

```sh
task download REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 MODEL=/data/wingman/models/Muse-Glimmer-1.5-30B-NVFP4
```

For text generation the CLI and server binaries default to CPU and 4-bit weights. Pass `-backend metal` to match the Mac tasks. The Go API keeps source precision when `Options.Bits` is zero. Other options include `-raw`, `-context`, `-temperature`, `-seed`, repeatable `-stop` and `-max-tokens` (default 256, or 1,024 for Mistral and high-effort Inkling). Use `-cache -` to turn off disk caching.

## Shared model directory

Downloads, the CLI, the server and the Go API use one directory per checkpoint, for example `~/.wingman/models/Qwen4-35B-A3B`. The first nonempty setting wins.

| Setting | Directory containing all models |
| --- | --- |
| `WINGMAN_MODELS` | `$WINGMAN_MODELS` |
| `WINGMAN_HOME` | `$WINGMAN_HOME/models` |
| Neither set | `$HOME/.wingman/models` |

You can export either variable in your shell or pass it to Task, for example `task inspect WINGMAN_HOME=/data/wingman`. A value passed to Task takes precedence over that same variable in the shell.

Use a snapshot name such as `-model Inkling-2-Mini` or `-dflash2 Muse-Glimmer-1.5-30B-INT4-assistant` to load from that directory. A path such as `./my-model` or `/data/my-model` takes precedence. Omitting `-model` selects Qwen4-35B-A3B. The native binaries only read local checkpoints.

Packed weights go in `$WINGMAN_HOME/cache/weights`, normally `~/.wingman/cache/weights`. `WINGMAN_MODELS` changes only the snapshot location. Use `-cache /path` or `engine.Options.CacheDir` to override the weights directory. Set it to `-` to disable the disk cache. The KV cache stays in memory. Different symlinks to the same snapshot share the packed weights. The cache keys include each shard’s resolved path and modification time, so a moved or replaced shard can require a new pack.

In another Go app, import `github.com/adrianliechti/wingman-engine` as `engine`. The functions `engine.HomeDir()`, `engine.ModelsDir()`, `engine.ModelPath("Inkling-2-Mini")` and `engine.WeightsDir()` return `(string, error)` and leave the filesystem unchanged. From a shell, run `bin/wingman models-dir` and `bin/wingman weights-dir`.

```sh
task download REPO=thinkingmachines/Inkling-2-Mini
bin/wingman inspect -model Inkling-2-Mini
WINGMAN_HOME=/data/wingman task inspect
WINGMAN_MODELS=/mnt/models task inspect REPO=thinkingmachines/Inkling-2-Mini
```

## Spark environment

On the configured Spark, start each shell with the following commands. Go and Task live under `/data/wingman/tools` and the model snapshots are shared under `/data/wingman/models`.

```sh
ssh -t ThinkStation
cd /data/wingman/engine
export PATH=/data/wingman/tools/go/bin:/data/wingman/tools/bin:/usr/local/cuda/bin:$PATH
export WINGMAN_HOME=/data/wingman
export CUDA_ARCH=sm_121a
```

Run `task test-gpu` to check the device using small local fixtures. With the default Qwen4 snapshot installed on the Mac, run `task test-gpu && task test-model && task bench` to check the device, verify an actual reply and measure throughput.

## Next steps

[Choose a model](../README.md#supported-models) · [Wingman server](server.md) · [Coding agents](agents.md) · [Model packages](architecture/weights.md) · [Benchmarks](benchmarks.md)
