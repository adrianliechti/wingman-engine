# Attention and prefill

[Architecture](../../README.md#architecture) · [Models](../../README.md#supported-models) · [Setup](../setup.md) · [Benchmarks](../benchmarks.md)

The [native backends](backends.md) share the operation graph. Each model chooses its attention pattern and how much history to keep. See [KV storage](kv-cache.md) for precision, paging and cache reuse.

[Sparse attention on both GPUs](#sparse-attention-on-both-gpus) · [Reducing work before the first tool call](#reducing-work-before-the-first-tool-call) · [Muse Glimmer and DFlash-2](#muse-glimmer-and-dflash-2) · [Index selection and residuals](#index-selection-and-residuals) · [Kernel references](#kernel-references)

## Sparse attention on both GPUs

The [Metal selector](../../internal/kernels/attention/selector.metal) and [CUDA indexer](../../internal/kernels/attention/index.cuh) score four learned query heads against 128-channel keys. Qwen4 selects 512 four-token blocks. Mistral selects 2,048 individual positions with signed head weights. On eligible prompt tiles, Metal uses FP32 SIMD-group matrix products. CUDA uses BF16 Tensor Cores with a leading term and two residual products. Both find a coarse cutoff, bound the possible score error using the query and key norms, and recompute candidates near the cutoff using the original FP32 reduction. The final radix pass breaks ties by earliest position. Standalone scores and short tails retain the original dot products.

The [CUDA selector](../../internal/kernels/attention/selector.cuh) can emit ordered block offsets directly. The [Metal dispatcher](../../internal/gpu/metal_darwin.m) groups ranking, scoring, softmax and mixing so they agree on one compact layout. Both preserve the accumulation order within a lane. The [Metal](../../testdata/attention.m) and [CUDA](../../testdata/attention.cu) tests compare selected positions and attention outputs with reference kernels, including signed scores, near ties, zero queries and partially filled blocks.

The Spark's biggest gain in **decode** came from carrying an ordered list of selected blocks all the way through softmax and value mixing. A 128K Qwen4 step visits 2,048 selected keys and at most three keys from the unfinished block. The old decode step still traversed the full history. For **prefill**, computing the selection scores on Tensor Cores made the largest difference with FP32 KV. The [selector](../../internal/kernels/attention/index.cuh) recomputes near-cutoff scores with the original FP32 reduction before resolving ties.

See [Qwen4 packed KV prefill](../models/qwen-4.md#qwen4-prefill-with-packed-kv-on-the-spark) and [sparse decode measurements](../models/qwen-4.md#sparse-attention-on-both-gpus) for kernel comparisons on the same input.

## Reducing work before the first tool call

Only the final prompt batch needs logits. The [GPU runner](../../internal/gpu/executor.go) now ends earlier batches at the last operation that changes the model's history. The [graph](../../internal/graph/cache.go) keeps keys, values and recurrent state. It can skip an assistant's ring buffer only when later rows in the same pass will overwrite every slot before the next proposal. This extends [Basalt’s Muse optimization](https://github.com/jesdga95/basalt/pull/3687) to other model graphs. Verification and draft generation still run in full.

Qwen4 and Mistral skip index queries while all keys fit in the attention budget. They still produce the keys for later rows, following [ds4’s dense prefix change](https://github.com/antirez/ds4/pull/1468). Both backends also process independent groups in Qwen4's [pooling](../../internal/kernels/attention/pool.inc) and [lexical convolution](../../internal/kernels/convolution/causal.inc) in parallel.

On Metal, [packed attention](../../internal/kernels/attention/prefill.metal) reuses scales and codes across key fragments. The [recurrent kernel](../../internal/kernels/recurrent/delta.metal) advances two state columns together. The mixer combines four residual streams while the projection results are still in threadgroup memory.

## Muse Glimmer and DFlash-2

Muse Glimmer's Metal prompt kernels share 64- and 128-token projection tiles for INT4 and NVFP4. A partial tile repeats the last input row and stores only valid outputs. For long attention rows, 512 threads compute exponentials while the original 32 lanes sum them in order.

During single-token generation, each SIMD group mixes 32 value channels or computes one row of a narrow key or value projection. DFlash-2 verification uses eight output channels per group on smaller projections and 16 on larger ones. The [NVFP4 decoder](../../internal/kernels/projection/decode.metal) looks up the 16 possible weight values in a 64-byte table and keeps the FP32 accumulation order.

On CUDA, a warp reuses each input across two output rows for a four-token verification tile or four rows for an eight-token tile. On SM 12.0a and 12.1a builds, the [NVFP4 decoder](../../internal/kernels/common/weights.inc) converts pairs of E2M1 values to half exactly and applies the scale in FP32. This works independently of the optional FP4 activation setting. During DFlash-2 verification, the target shares value reads across pairs of query heads. The assistant shares a sliding window across every query in its masked block on both backends.

Muse’s feed-forward layers use the same input for two large projections. Metal computes corresponding gate and up rows together and passes the activated values directly to the down projection. CUDA combines gating and input packing when the down projection uses FP16. Both round after the FP32 gate calculation. Calibrated CUDA FP4 projections keep their own input scaling.

A seven-proposal draft plus its preceding token fills an eight-row tile. The CUDA [projection dispatcher](../../internal/kernels/projection/dispatch.cuh) recognizes the DFlash-2 assistant by its final edge scores and uses the same small-batch kernel as shorter drafts. An eight-token target prompt still uses the prefill kernel.

The DFlash-2 assistant computes attention over a masked block. For each group of four query heads, both backends read each key once. Metal shares each value read across two heads and CUDA shares it across all four. The target keeps the causal mask for each branch. For long CUDA sequences the [attention kernel](../../internal/kernels/attention/decode.cuh) changes the order of work to reuse keys in L2. The summation order within each output stays the same.

See [Muse configurations and measurements](../models/muse-glimmer-1.5.md#benchmarks) for the effect on complete requests.

## Index selection and residuals

Both [Metal](../../internal/kernels/attention/selector.metal) and [CUDA](../../internal/kernels/attention/index.cuh) group the four indexer heads for each query in one lane. This avoids exchanging partial sums across lanes. We tested [Basalt’s distributed reduction](https://github.com/jesdga95/basalt/pull/3688) and then adapted its [Mistral scoring layout](https://github.com/jesdga95/basalt/pull/3373) to Wingman's own matrix formats.

On the Spark, the selector reuses exact scores near the cutoff and falls back to a full selection pass for wide ties. [Compact softmax](../../internal/kernels/attention/softmax.cuh) uses warp ballots to find each lane's values in the original summation order. [Grouped INT4 experts](../../internal/kernels/experts/tensor.cuh) share input tiles across warps. Large Qwen4 batches also compute the next four gates while the normalized residual is still in shared memory.

Mistral 5 Nano uses three residual streams. [CUDA](../../internal/kernels/residual/mistral.cuh) can update them, combine them for the next reader and normalize the result in one kernel. The updated streams remain available to a second reader with different gains. On Metal, the [recurrent kernel](../../internal/kernels/recurrent/delta.metal) processes two columns together through each of the three ordered updates.

The [fixed-input comparison](../benchmarks.md#fixed-input-prefill) measures the combined effect of these changes.

## Kernel references

[Basalt's Qwen4 scorer](https://github.com/jesdga95/basalt/blob/2c7ec421621d7cac0ca11a2e5af447ac2e8103d9/src/models/qwen4exp/kernels/qsa_select_scores.cuh) and [two-pass selection](https://github.com/jesdga95/basalt/blob/2c7ec421621d7cac0ca11a2e5af447ac2e8103d9/src/models/qwen4exp/kernels/qsa_select_two_pass.cuh) informed the sparse attention work. Wingman keeps its own weight layout, rechecks candidates near the selection boundary in FP32 and uses separate [projection](../../internal/kernels/projection/dispatch.cuh), [expert](../../internal/kernels/experts/dispatch.cuh) and [attention](../../internal/kernels/attention/dispatch.cuh) paths. The measurements here run Wingman. No Basalt build or model conversion is required.

The CUDA kernels use [grouped experts](../../internal/kernels/experts/tensor.cuh), [tiled attention](../../internal/kernels/attention/prefill.cuh) and [recurrent scans](../../internal/kernels/recurrent/delta.cuh). Useful references include [ds4's Qwen4 implementation](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4_qwen4_cuda.cuh) and [llama.cpp's quantized matrix multiplication](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-cuda/mmq.cuh). The Metal paths use SIMD-group matrix operations and compact routed tokens into tiles, informed by [ds4's routed projections](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/metal/mistral5.metal) and llama.cpp’s [large](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-metal/kernels/mul_mm.metal) and [small](https://github.com/ggml-org/llama.cpp/blob/3e09b6332076c062356d4fd3201247cb2d2b8d7d/ggml/src/ggml-metal/kernels/mul_mv_mma.metal) Metal projections. Neither project is a runtime dependency.
