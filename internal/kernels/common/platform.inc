// Each row is handled by a single 32-lane SIMD group. The CUDA build
// includes this same source with the platform intrinsics below.
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define WM_DEVICE device
#define WM_INLINE inline
#define WM_LANES 32
#define WM_BODY(name) inline void name##_body( \
    device float *out, device const float *x, device const float *y, device const uint *w, \
    wm_params p, uint row, uint lane)
// Image batches have no token buffer. Keep the load out of every
// kernel that does not consume an ID, even under shader validation.
#define WM_KERNEL(name) WM_METAL_KERNEL(name,false)
#define WM_TOKEN_KERNEL(name) WM_METAL_KERNEL(name,true)
#define WM_METAL_KERNEL(name,use_ids) WM_BODY(name); kernel void name( \
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const float *y [[buffer(2)]], device const uint *w [[buffer(3)]], \
    constant wm_params &args [[buffer(4)]], constant int *ids [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
    wm_params p = args; \
    uint t = p.first + group.y; \
    p.position += p.bidirectional ? p.batch-1 : t; \
    if (use_ids) p.token = ids ? uint(ids[p.streams>1 ? t/p.streams : t]) : 0; \
    name##_body(out+t*p.outStep, x+t*p.xStep, y+t*p.yStep, w+t*p.wStep, p, group.x, lane); \
} WM_BODY(name)
inline float wm_float(uint bits) { return as_type<float>(bits); }
inline uint wm_bits(float x) { return as_type<uint>(x); }
inline float wm_half(uint bits) { return float(as_type<half>(ushort(bits))); }
#define wm_sum simd_sum
#define wm_max simd_max
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
__device__ __forceinline__ void wm_decode_params(wm_params &p) {
    if (p.decode) {
        p.token=p.decode[0];
        p.position=p.origin=p.decode[1];
    }
}
#define WM_DEVICE
#define WM_INLINE __device__ inline
#define WM_LANES 32
#define WM_BODY(name) __device__ __forceinline__ void name##_body( \
    float *out, const float *x, const float *y, const uint *w, wm_params p, uint row, uint lane)
#define WM_KERNEL(name) WM_BODY(name); __global__ void name( \
    float *out, const float *x, const float *y, const uint *w, wm_params p, const int *ids) { \
    wm_decode_params(p); \
    uint t=p.first+blockIdx.y; p.position+=p.bidirectional ? p.batch-1 : t; p.token=ids ? ids[p.streams>1 ? t/p.streams : t] : p.token; \
    name##_body(out+t*p.outStep,x+t*p.xStep,y+t*p.yStep,w+t*p.wStep,p,blockIdx.x,threadIdx.x); \
} WM_BODY(name)
WM_INLINE float wm_float(uint bits) { return __uint_as_float(bits); }
WM_INLINE uint wm_bits(float x) { return __float_as_uint(x); }
WM_INLINE float wm_half(uint bits) { return __half2float(__ushort_as_half((unsigned short)bits)); }
WM_INLINE float wm_sum(float v) {
    for (int s=16; s; s/=2) v += __shfl_xor_sync(0xffffffff, v, s);
    return v;
}
WM_INLINE float wm_max(float v) {
    for (int s=16; s; s/=2) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, s));
    return v;
}
#else
// The scalar test harness defines the same primitives on machines without a GPU.
#include "scalar.h"
#endif

#ifndef WM_TOKEN_KERNEL
#define WM_TOKEN_KERNEL(name) WM_KERNEL(name)
#endif

// Elementwise rows without SIMD reductions can span a larger CUDA block.
#if defined(__CUDACC__)
#define WM_ROW_THREADS blockDim.x
#else
#define WM_ROW_THREADS WM_LANES
#endif
