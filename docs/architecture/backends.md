# Native backends

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

Models choose operations and supply their parameters. The [CPU](../../internal/cpu) and [GPU](../../internal/gpu) packages manage execution, caches and device buffers. Implementations of an operation live together under [internal/kernels](../../internal/kernels/README.md). For example, [grouped attention](../../internal/kernels/attention) serves text, vision, speech and diffusion.

`engine.Open` selects the checkpoint implementation once. For speech, embeddings and scoring, the engine keeps the corresponding [task interface](../../pkg/model) and serializes calls to it. A transcriber can also implement [streaming transcription](../../pkg/model/transcription.go), and an embedder can provide [video frame selection](../../pkg/model/embedding.go). The CLI and server use these capabilities without matching checkpoint names. Text generation uses the [graph executor](../../internal/graph/executor.go) directly to manage decoding sessions.

[Build and test](#build-and-test) · [Execution and memory](#execution-and-memory) · [Metal](#metal) · [DGX Spark](#dgx-spark) · [Related guides](#related-guides)

## Build and test

`task gpu` and `task gpu-server` use cgo for GPU inference. On macOS the bridge calls the Objective-C Metal host. On Linux it calls the CUDA library built by `nvcc`. The CPU engine works with `CGO_ENABLED=0`. `task cli` and `task build-server` use that setting to build CPU-only binaries. Explicit GPU requests fail if the device is unavailable.

The [server workspace](../../server/go.work) links CPU, Metal and CUDA builds to the engine in this checkout. To run its tests, use `(cd server && go test ./...)` from the project root.

`task test-gpu` compares device logits with Go at source, 4-bit and 8-bit precision. The small test model exercises both attention types, including block selection. The published context limit comes from the model metadata. Qwen4 indexes blocks of keys. Mistral indexes individual keys. Both allocate the index up front. With Qwen4 and Muse on Metal, [linear KV buffers](../../internal/gpu/cache.go) start at up to 4,096 positions and grow in multiples of 4,096 up to the context limit. They retain the largest allocation until the engine closes. Muse’s 13 full-attention layers start at 104 MiB for FP32 KV and grow to 3.25 GiB at 131,072 tokens. Its 39 sliding layers keep 195 MiB of FP32 KV at this context size. The assistant has a separate cache. Mistral and Qwen4 on CUDA reserve KV up front.

## Execution and memory

Both GPU backends [reuse temporary buffers](../../internal/graph/scratch.go) for intermediate results with disjoint lifetimes. Each layer keeps its own recurrent history for chat and prompt reuse. The GPU sizes each chunk using the number of visible keys. It bounds the score workspace separately from KV storage. On long Qwen4 prompts, Metal and CUDA can limit each score row to 2,048 selected keys plus up to three unpooled tokens per head with FP32, INT8 or INT4 KV. The [CUDA prefill kernels](../../internal/kernels/attention/compact.cuh) unpack only the selected blocks, sharing each key across eight query heads and each value across four. The [CUDA test](../../testdata/attention.cu) checks the output against dense masked attention with the same KV precision, including a batch that ends at position 131,072.

The prompt batch controls how many input tokens the GPU processes together. Lower it to reduce temporary memory use. For Qwen4 and Mistral, `WINGMAN_METAL_BATCH` defaults to 512 and accepts 1–1,024. `WINGMAN_CUDA_BATCH` defaults to 2,048 and accepts 1–2,048. For Muse the default and maximum are 512 on Metal and 1,024 on CUDA. Inkling uses up to 512 on Metal and 2,048 on CUDA. Its sliding attention reserves 2,048 extra slots so a prompt chunk never overwrites keys it still needs. Use `WINGMAN_METAL_GROUPED=0 task bench` to disable grouped experts.

## Metal

On Apple silicon, Metal uses one command buffer per prompt chunk. [Dense projections](../../internal/kernels/projection/prefill.metal) accumulate in FP32. For Muse with FP32 KV, wide prefill projections use FP16 operands from 48 tokens per batch. On INT4 projections with at least 4,096 output channels and whole blocks of 128 tokens, the GPU converts the input once and shares each tile of weights across 128 tokens. Smaller batches and devices without enough workspace use 64-token tiles. Short verification batches keep FP32 operands. On long Muse prompts the [Metal scheduler](../../internal/gpu/metal_darwin.m) divides attention into smaller batches so the projections can still use 512 tokens at a time. Sliding layers use only the visible window for each score row. [Routed experts](../../internal/kernels/experts/route.metal) share unpacked weights across up to 32 tokens. Recurrent kernels advance in token order. Only the last prompt row needs the vocabulary projection. Short expert batches and Muse verification blocks can multiply directly in SIMD-group registers. Ordinary decode uses one command buffer per step.

On macOS 15 and later, Wingman requests [Metal residency](https://developer.apple.com/documentation/metal/mtlresidencyset) for mapped weights while validating subsequent files on unified-memory devices. It stops adding weights above the recommended working set and ends the request after the first GPU command completes. This follows the idea behind [Splash’s residency management](https://github.com/incoai/splash/blob/f3e5792cbc15d0faeea8236c0e62cb3caba0f9d4/runtime/metal/Residency.hpp). Set `WINGMAN_METAL_RESIDENCY=0` to disable the loading hint.

### Matrix operations on the M4 Max

The 40-core [M4 Max](https://support.apple.com/en-us/121554) reported `applegpu_g16s`, [Apple9](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf), Metal 4, 32 lanes per SIMD group and 32 KiB of threadgroup memory. Wingman uses 8×8 SIMD-group matrices on the GPU. The CPU separately reports SME and SME2. The probe below ran FP32, FP16 and BF16 outer products into FP32, and signed INT8 into INT32, with a 512-bit streaming vector length. These Metal shaders don't use the CPU matrix unit or the separate Neural Engine.

[Metal Performance Primitives](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf) accepts low-bit tensor types on this GPU. Apple describes [dedicated GPU Neural Accelerators](https://developer.apple.com/videos/play/tech-talks/111432/) starting with M5 and A19. Earlier GPUs run optimized shaders. A successful INT4 or FP4 operation on the M4 therefore tells us which formats we can submit, without establishing a native low-bit instruction.

The optional [probe](../../testdata/metal-matrix.mm) checks every output and times a 16×16×512 product with reused inputs. On the Max, median rates across seven timings were 15.04 TOP/s for FP16 × FP16, 13.64 for FP16 × INT4, 11.06 for FP4 × FP4 and 10.14 for FP16 × MXFP4. These are hot matrix products. Qwen4's affine INT4 weights also need a per-group scale and offset. Muse's NVFP4 and Mistral's MXFP4 use different block sizes and scales.

```sh
# Optional on Apple silicon with the macOS 27 SDK and Metal 4.1
mkdir -p .cache
clang++ -O2 -std=c++17 -mcpu=native -fobjc-arc -framework Foundation -framework Metal \
  testdata/metal-matrix.mm -o .cache/metal-matrix
.cache/metal-matrix
```

## DGX Spark

Run from a checkout on the Spark with Go, Task, curl, a C++ compiler and a CUDA toolkit supporting the GB10. Put `nvcc` on PATH. The first GPU build compiles for the local device and links the CUDA runtime statically. The NVIDIA driver is still required. Set `CUDA_HOME` for a nonstandard toolkit root or `CUDA_ARCH` to override `native`.

```sh
task test-gpu BACKEND=cuda
task bench-chat MODEL=/data/wingman/models/Qwen4-35B-A3B BACKEND=cuda
```

On CUDA, the [router](../../internal/kernels/experts/route.cuh) groups tokens by expert and reduces the result in top-k order. Its [matrix kernel](../../internal/kernels/experts/tensor.cuh) accepts BF16, affine INT4 and INT8, and MXFP4 experts. It also handles Inkling’s interleaved NVFP4 and MXFP8 experts. The first expert projection packs its output directly into the order used by the second projection. The [dense kernel](../../internal/kernels/projection/tensor.cuh) accumulates in FP32 and can combine Qwen4’s gate projection and mixing of four residual streams in one launch. Wide INT4 and uncalibrated NVFP4 Muse projections use FP16 operands with the input converted once per projection for prompt batches of at least 48 tokens with FP32 KV. Other high-precision tensor paths use a leading BF16 value and a BF16 residual. The [native NVFP4 kernel](../../internal/kernels/projection/nvfp4.cuh) handles calibrated Muse MLP projections on supported Blackwell devices.

With FP32 KV and a compatible CUDA 12+ build, fused attention processes prompt batches of at least 32 tokens. It uses temporary FP16 query, key and value vectors with FP32 accumulation and an online softmax. Verification and decode still use the FP32 KV cache.

- Muse INT4 and higher-precision NVFP4 automatically use a [16-head kernel](../../internal/kernels/attention/muse_flash.cuh) up to position 262,144. A warp shares each key and value across the 16 query heads. Full prompt batches can continue after the sliding window wraps. Muse with only the FP4 switch keeps FP32 attention. Its [sliding-window kernel](../../internal/kernels/attention/window.cuh) preserves the order of the separate reductions.
- For Qwen4 and Mistral 5 with packed dense weights, or for Inkling, set `WINGMAN_CUDA_FP16=1` to enable [fused attention](../../internal/kernels/attention/flash.cuh) through 131,072 tokens. Inkling processes eight consecutive positions together and accounts for its learned relative biases and attention sink. At the limit, Inkling uses 512 MiB of temporary space for the FP16 keys and values. Beyond it, the engine switches to smaller prompt batches and separate attention kernels.

To isolate CUDA paths in benchmarks, set `WINGMAN_CUDA_GROUPED=0`, `WINGMAN_CUDA_ATTENTION=0` or `WINGMAN_CUDA_TENSOR=0` individually.

## Related guides

[Attention and prefill](attention.md) · [KV cache and prompt reuse](kv-cache.md) · [Images and video](vision.md) · [Build environment](../setup.md)
