# Model files and quantization

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

Wingman loads Hugging Face safetensors and standalone packages. See [setup](../setup.md#download-a-checkpoint) for downloading, verifying and inspecting checkpoints.

[Weight precision and cache](#weight-precision-and-cache) · [Standalone packages](#standalone-packages) · [NVIDIA Model Optimizer exports](#nvidia-model-optimizer-exports) · [Expert offloading](#expert-offloading)

## Weight precision and cache

For local Qwen4 weight settings, see [Qwen4 precision](../models/qwen-4.md#local-weight-precision). For Muse, Mistral and Inkling, `BITS=4` and `BITS=0` keep the shipped weights. Mistral, original Qwen4, Google Gemma 4 and Jina Decision accept `BITS=8`.

On first open the [Qwen4 packer](../../internal/checkpoint/weight.go) converts eligible matrices and expert tensors in bounded chunks. INT4 fits a BF16 scale and offset per group using two least-squares updates. INT8 uses an FP32 scale and offset per 64 values. Small control projections and router weights keep their original precision.

The Go API, CLI, server and benchmark tasks share the [packed weight cache](../setup.md#shared-model-directory). Writes are atomic. If you have a checkout with an older `.cache/weights` directory, pass `-cache .cache/weights` to keep using it or move its contents to the shared directory when no jobs are packing weights. Cache keys include the resolved absolute path of the source shard. A snapshot reached through a symlink shares the same packed files. If only the old symlink key exists, the loader tries to hard-link it to the resolved key. Large entries are memory-mapped and checked for corruption. The INT4 layout has its own cache key. An upgrade rebuilds the 4-bit files once and leaves existing files in place, so allow about 22 GB of additional space if you already have a 4-bit cache. INT8 files are reusable. Replacing a snapshot while preserving modification times requires a fresh cache directory.

## Standalone packages

Use `pack` when you want to move or deploy a model without the original shards or the machine’s weight cache. Start from a local floating-point Qwen4 or Gemma 4 snapshot. Ordinary inference still works directly from that snapshot.

The [Qwen4 packaging example](../models/qwen-4.md#qwen4-packing-and-calibration) shows how to plan, write and verify a package. For Gemma 4, use the [local weight settings](../models/gemma-4.md#local-weight-precision).

`OUTPUT` is a filesystem path to a new directory. Allow `OutputBytes` free on that volume while keeping the source. The [writer](../../internal/checkpoint/export.go) streams to a sibling staging directory, checks the result, then renames it into place. It reuses valid local packs on a cache hit. Misses go directly to the output. Use `-cache -` to skip cache reads. No input files are removed. Move the entire directory, including `wingman.json`, `weights-*.wm`, tokenizer, config and other assets. The package keeps vision and optional MTP tensors. Check the model’s terms before distributing it.

`task inspect MODEL=./models/qwen-small` reports the stored layout and decoder size. `task verify` or `wingman inspect -verify` also reads every tensor, including lazy embeddings and optional components. Version 1 checks asset SHA-256 hashes and per-tensor CRC32 for accidental corruption. Use a trusted source for the package itself. The CLI, server and `engine.Open` pick up its precision automatically. Leave weight options unset or at zero. Conflicting overrides fail at open. KV precision remains configurable.

The CLI defaults to `-bits 4`. `engine.Pack(ctx, source, output, engine.PackOptions{Bits: 4})` uses the same setting. Zero in Go preserves source precision. `-expert-bits` and `-expert-group-size` work like the generation options. Add `-revision` to record a source revision. Use `-dry-run` to get the exact planned file size from metadata without writing files. The `auto` profile also runs its calibration during a dry run.

| Packing option | Effect |
| --- | --- |
| `-profile uniform` (default) | Use the requested precision for eligible matrices, preserving small control weights and routers. |
| `-profile auto` | Measure dense INT8 upgrades from an INT4 baseline using representative text and a decoder weight budget. Routed expert precision stays fixed. |

Qwen4 has additional [profiles and table formats](../models/qwen-4.md#qwen4-packing-and-calibration).

## NVIDIA Model Optimizer exports

The three pinned [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) layouts load directly with `BITS=4` or `BITS=0`. Wingman keeps the E2M1 codes, E4M3 scale per 16 values and the global scale of each projection. It uses its own activation and KV math. A static FP8 object or the name `"NVFP4"` in `kv_cache_scheme` describes the export. Select the runtime cache separately with `KV_BITS`. Expert precision overrides and offline repacking are unavailable for these releases. `StoredWeightBytes` reports the decoder payload. Allow about 17.64 GB for Gemma 26B, 31.48 GB for Gemma 31B or 23.77 GB for Qwen4, plus runtime buffers. Smaller downloads can still need more memory than local affine INT4.

The CPU reads NVIDIA’s routed experts through shared read-only file mappings on supported platforms. The GPU can also stage them on demand. On Metal, the loader reads selected projections directly into shared GPU buffers.

See [Gemma 4 NVFP4](../models/gemma-4.md#nvidia-nvfp4) and [Qwen4 NVFP4](../models/qwen-4.md#nvidia-nvfp4) for commands and memory budgets.

## Expert offloading

Set `EXPERT_CACHE_MIB` (`-expert-cache-mib` in the CLI or server, `Options.ExpertCacheBytes` in Go) to cap GPU storage for the routed experts of Qwen4 or Gemma 4 MoE. Zero keeps all weights resident. The budget rounds down to whole layers so every expert can participate in one prompt batch. For Qwen4-35B-A3B the minimum is 480 MiB at INT4, 432 MiB at INT4 with groups of 64, or 864 MiB at INT8. An undersized budget fails at open with the required size. Allow additional space for dense weights, shared experts, KV and workspace.

```sh
task server BACKEND=cuda EXPERT_CACHE_MIB=4096
task bench BACKEND=metal EXPERT_CACHE_MIB=1024 PREFILL=128 DECODE=32
```

The [expert cache](../../internal/gpu/offload.go) keeps source or packed weights on the host. Large matrices can use file mappings so the OS can reclaim cold pages. Disabling the packed weight cache with `-cache -` requires enough host memory for all packed experts. On unified-memory devices, host pages and GPU allocations both use system RAM.

Each router selects the rows to upload. The GPU keeps recently used experts across requests and reuses the same projections for prefill, decode and Qwen4 MTP. Reading the routing decisions back adds latency and disables CUDA Graph replay while offloading. `Engine.ExpertCacheStats()` reports total routed weight bytes, GPU allocation, cumulative uploaded weight bytes and cache hits and misses. Each distinct expert selected in one layer and batch counts once.

See [Qwen4 expert cache measurements](../models/qwen-4.md#expert-offloading) for the memory and throughput trade-off on the GB10. [KV cache precision](kv-cache.md#precision) is independent of weight packing.
