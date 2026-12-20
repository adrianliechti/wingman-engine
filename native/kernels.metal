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
#define WM_KERNEL(name) WM_BODY(name); kernel void name( \
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const float *y [[buffer(2)]], device const uint *w [[buffer(3)]], \
    constant wm_params &args [[buffer(4)]], constant int *ids [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
    wm_params p = args; \
    uint t = p.first + group.y; \
    p.position += p.bidirectional ? p.batch-1 : t; p.token = uint(ids[p.streams>1 ? t/p.streams : t]); \
    name##_body(out+t*p.outStep, x+t*p.xStep, y+t*p.yStep, w+t*p.wStep, p, group.x, lane); \
} WM_BODY(name)
inline float wm_float(uint bits) { return as_type<float>(bits); }
inline float wm_half(uint bits) { return float(as_type<half>(ushort(bits))); }
#define wm_sum simd_sum
#define wm_max simd_max
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#define WM_DEVICE
#define WM_INLINE __device__ inline
#define WM_LANES 32
#define WM_BODY(name) __device__ __forceinline__ void name##_body( \
    float *out, const float *x, const float *y, const uint *w, wm_params p, uint row, uint lane)
#define WM_KERNEL(name) WM_BODY(name); __global__ void name( \
    float *out, const float *x, const float *y, const uint *w, wm_params p, const int *ids) { \
    uint t=p.first+blockIdx.y; p.position+=p.bidirectional ? p.batch-1 : t; p.token=ids ? ids[p.streams>1 ? t/p.streams : t] : p.token; \
    name##_body(out+t*p.outStep,x+t*p.xStep,y+t*p.yStep,w+t*p.wStep,p,blockIdx.x,threadIdx.x); \
} WM_BODY(name)
WM_INLINE float wm_float(uint bits) { return __uint_as_float(bits); }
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

// Elementwise rows without SIMD reductions can span a larger CUDA block.
#if defined(__CUDACC__)
#define WM_ROW_THREADS blockDim.x
#else
#define WM_ROW_THREADS WM_LANES
#endif

// OCP E2M1 codes, two per byte. The shared E8M0 scale applies to 32 values.
WM_INLINE float wm_mx(uint code, float scale) {
    uint mag=code&7u;
    float f=mag<4 ? float(mag)*0.5f : float(2+(mag&1u))*float(1u<<((mag-4)/2));
    return (code&8u ? -f : f)*scale;
}
WM_INLINE float wm_e4m3(uint v) {
    return v<8 ? float(v)*(1.0f/512) : wm_float((v<<20)+(120u<<23));
}
WM_INLINE float wm_nv_scale(WM_DEVICE const uint *w,uint i,uint elements) {
    uint v=(w[elements/8+i/64]>>(8*((i/16)%4)))&255u;
    return wm_e4m3(v)*wm_float(w[elements/8+elements/64]);
}
WM_INLINE float wm_read(WM_DEVICE const uint *w, uint i, uint format, uint elements) {
    if (format == 0) return wm_float(w[i]);
    if (format==WM_NVFP4) return wm_mx(w[i/8]>>(4*(i%8)),wm_nv_scale(w,i,elements));
    if (format==WM_FRACTIONAL) {
        uint meta=w[elements/8+i/256];
        uint q=(w[i/8]>>(4*(i%8)))&15u;
        return (float(q)+wm_half(meta>>16))*wm_half(meta);
    }
    if (format < 4) {
        uint bits = (w[i / 2] >> (16 * (i % 2))) & 65535;
        return format == 1 ? wm_float(bits << 16) : wm_half(bits);
    }
    uint perWord = 32 / format;
    uint q = (w[i / perWord] >> (format * (i % perWord))) & ((1u << format) - 1);
    if (format==4) {
        uint pair=w[elements/8+i/32];
        return float(q)*wm_float(pair<<16)+wm_float(pair&0xffff0000u);
    }
    uint base = elements / perWord + i / 64;
    return float(q) * wm_float(w[base]) + wm_float(w[base + elements / 64]);
}

#if defined(__METAL_VERSION__)
// The first value occupies the low nibble. A packed word never crosses
// a 32-element affine group, so both vectors use the same scale and bias.
inline float4 wm_unpack4(uint bits, float scale, float bias) {
    uint4 q = (uint4(bits) >> uint4(0,4,8,12)) & 15u;
    return float4(q)*scale + bias;
}

inline float4 wm_unpack8(uint bits, float scale, float bias) {
    return float4(as_type<uchar4>(bits))*scale+bias;
}

// All eight E2M1 magnitudes are exactly representable as half. Construct
// their bits with narrow integer operations, then scale in FP32.
inline float4 wm_e2m1x4(uint word, float scale) {
    ushort4 u=ushort4(ushort(word))>>ushort4(0,4,8,12), m=u&7u;
    ushort4 b=select((m&1u)*ushort(14u<<10),(m<<9)+ushort(14u<<10),m>=2u);
    return float4(as_type<half4>(b^((u&8u)<<12)))*scale;
}

// Expand four adjacent BF16 weights without converting through FP16.
inline float4 wm_bfloat4(uint2 v) {
    return as_type<float4>(uint4(v.x<<16, v.x&0xffff0000u, v.y<<16, v.y&0xffff0000u));
}
#endif

// One packed FP16 scale/offset pair per 256 weights for Muse. The other
// 4-bit format stores BF16 scales and biases for groups of 32 or 64.
typedef struct { float scale, bias; } wm_affine;
WM_INLINE wm_affine wm_affine4(WM_DEVICE const uint *w, uint idx, wm_params p) {
    wm_affine a;
    if (p.format==WM_FRACTIONAL) {
        uint meta=w[p.elements/8+idx/32];
        a.scale=wm_half(meta);
        a.bias=wm_half(meta>>16)*a.scale;
    } else {
        uint pair=w[p.elements/8+(idx>>(2u+p.q4Group64))];
        a.scale=wm_float(pair<<16);
        a.bias=wm_float(pair&0xffff0000u);
    }
    return a;
}

// Return a lane's partial dot product. Decode and the two routed expert
// projections take this path. Dense prompt projections use a tiled GEMM.
WM_INLINE float wm_dot(WM_DEVICE const uint *w, WM_DEVICE const float *x,
                       uint base, wm_params p, uint tid) {
#if defined(__METAL_VERSION__)
    if (p.format == 1 && p.width%4 == 0) {
        device const float4 *in4 = reinterpret_cast<device const float4 *>(x);
        device const uint2 *bf = reinterpret_cast<device const uint2 *>(w+base/2);
        float4 sum=0.0f;
        for (uint i=tid;i<p.width/4;i+=WM_LANES)
            sum+=in4[i]*wm_bfloat4(bf[i]);
        return dot(sum,float4(1.0f));
    }
#endif
    if (p.format==WM_MXFP8) {
        float acc=0.f;
        for (uint i=tid;i<p.width/4;i+=WM_LANES) {
            uint k=base/4+i, code=w[k];
            uint e=(w[p.elements/4+k/32]>>((k/8%4)*8))&255u;
            float scale=e ? wm_float(e<<23) : 0x1p-127f;
            float part=0.f;
            for (uint j=0;j<4;j++) {
                uint v=code>>(8*j);
                float value=wm_e4m3(v&127u);
                part+=x[4*i+j]*((v&128u) ? -value : value);
            }
            acc+=part*scale;
        }
        return acc;
    }
    if (p.format==WM_MXFP4 || p.format==WM_NVFP4 || p.format==WM_EXPERT_NVFP4) {
        float outer=0.f;
        if (p.format==WM_EXPERT_NVFP4) {
            uint factors=p.elements/8+p.elements/64;
            outer=wm_float(w[factors+1+base/w[factors]]);
        }
#if defined(__METAL_VERSION__)
        device const float4 *v=reinterpret_cast<device const float4 *>(x);
        float4 lo=0, hi=0;
#else
        float acc=0;
#endif
        for (uint i=tid;i<p.width/8;i+=WM_LANES) {
            uint idx=base/8+i, code=w[idx];
            uint exponent=(w[p.elements/8+idx/16]>>(8*((idx/4)%4)))&255u;
            float scale=p.format==WM_EXPERT_NVFP4 ?
                outer*wm_e4m3((w[p.elements/8+idx/8]>>(((idx/2)%4)*8))&255u) :
                p.format==WM_NVFP4 ? wm_nv_scale(w,idx*8,p.elements) :
                (exponent ? wm_float(exponent<<23) : 0x1p-127f);
#if defined(__METAL_VERSION__)
            lo+=v[2*i]*wm_e2m1x4(code,scale);
            hi+=v[2*i+1]*wm_e2m1x4(code>>16,scale);
#else
            #pragma unroll
            for (uint j=0;j<8;j++) acc+=x[8*i+j]*wm_mx(code>>(4*j),scale);
#endif
        }
#if defined(__METAL_VERSION__)
        return dot(lo+hi,float4(1.0f));
#else
        return acc;
#endif
    }
    if (p.format == 4 || p.format == WM_FRACTIONAL) {
#if defined(__METAL_VERSION__)
        device const float4 *in4 = reinterpret_cast<device const float4 *>(x);
        float4 lo=0.0f, hi=0.0f;
#else
        float sum=0;
#endif
        for (uint i=tid; i<p.width/8; i+=WM_LANES) {
            uint idx=base/8+i;
            uint word=w[idx];
            wm_affine a=wm_affine4(w,idx,p);
            float scale=a.scale, bias=a.bias;
#if defined(__METAL_VERSION__)
            lo+=in4[2*i]*wm_unpack4(word,scale,bias);
            hi+=in4[2*i+1]*wm_unpack4(word>>16,scale,bias);
#else
            for (uint j=0;j<8;j++)
                sum+=x[8*i+j]*(float((word>>(4*j))&15u)*scale+bias);
#endif
        }
#if defined(__METAL_VERSION__)
        return dot(lo+hi,float4(1.0f));
#else
        return sum;
#endif
    }
#if defined(__CUDACC__) || defined(__METAL_VERSION__)
    if (p.format==8) {
        float sum=0;
        for (uint i=tid;i<p.width/8;i+=WM_LANES) {
            uint idx=base/8+i, group=p.elements/4+idx/8;
            float scale=wm_float(w[group]), bias=wm_float(w[group+p.elements/64]);
            uint2 codes=reinterpret_cast<WM_DEVICE const uint2 *>(w)[idx];
            float4 a=reinterpret_cast<WM_DEVICE const float4 *>(x)[2*i];
            float4 b=reinterpret_cast<WM_DEVICE const float4 *>(x)[2*i+1];
#if defined(__METAL_VERSION__)
            sum+=dot(a,wm_unpack8(codes.x,scale,bias))+dot(b,wm_unpack8(codes.y,scale,bias));
#else
            #pragma unroll
            for (int j=0;j<4;j++) sum+=reinterpret_cast<float *>(&a)[j]*(float((codes.x>>(8*j))&255u)*scale+bias);
            #pragma unroll
            for (int j=0;j<4;j++) sum+=reinterpret_cast<float *>(&b)[j]*(float((codes.y>>(8*j))&255u)*scale+bias);
#endif
        }
        return sum;
    }
#endif
    float v = 0;
    for (uint i=tid; i<p.width; i+=WM_LANES)
        v += x[i] * wm_read(w, base+i, p.format, p.elements);
    return v;
}

WM_INLINE uint wm_slot(uint position, wm_params p) {
    return p.slots ? position%p.slots : position;
}
WM_KERNEL(wm_project) {
    float v=wm_sum(wm_dot(w,x,row*p.width,p,lane));
    if (lane == 0) out[wm_slot(p.position,p) * p.stride + row] = v;
}

WM_INLINE uint wm_visible(wm_params p) {
    return p.window && p.position+1>p.window ? p.window : p.position+1;
}

// One scale and 4 or 8 packed 32-bit words per group of 32 channels.
// Read and write the codes as integers, including bit patterns that are NaNs.
WM_KERNEL(wm_pack_kv) {
    uint bits=p.kvBits, per=32/bits, zero=(1u<<(bits-1))-1;
    uint base=(wm_slot(p.position,p)*(p.stride/32)+row)*(bits+1);
    float peak=0;
    for (uint j=lane;j<32;j+=WM_LANES) peak=fmax(peak,fabs(x[row*32+j]));
    float scale=wm_max(peak)/float(zero);
    if (!lane) out[base]=scale;
    for (uint i=lane;i<bits;i+=WM_LANES) {
        uint word=0;
        for (uint k=0;k<per;k++) {
            float v=x[row*32+i*per+k];
            uint q=scale==0 ? zero : uint(v/scale+float(zero)+0.5f);
            word|=q<<(k*bits);
        }
        reinterpret_cast<WM_DEVICE uint *>(out)[base+1+i]=word;
    }
}
WM_INLINE float wm_kv(WM_DEVICE const float *cache, uint index, uint bits) {
    if (!bits) return cache[index];
    uint base=(index/32)*(bits+1), j=(index%32)*bits;
    uint word=reinterpret_cast<WM_DEVICE const uint *>(cache)[base+1+j/32];
    uint q=(word>>(j%32))&((1u<<bits)-1);
    return (float(q)-float((1u<<(bits-1))-1))*cache[base];
}
WM_KERNEL(wm_score) {
    uint count=wm_visible(p);
    if (row >= p.groups*count) return;
    uint h = row / count;
    uint t = p.position+1-count + row % count;
    if (p.indexed==WM_SELECTED_KEYS) {
        if (p.position>=count) t=uint(wm_float(w[row%count]));
    } else if (p.indexed==WM_BLOCK_MASK && wm_float(w[t/4]) == 0.0f) {
        if (lane == 0) out[row] = -3.4028234e38f;
        return;
    }
    uint k = wm_slot(t,p) * p.stride + (h / p.headsPerKV) * p.width;
    float score = 0;
    for (uint i=lane; i<p.width; i+=WM_LANES) score += x[h*p.width+i]*wm_kv(y,k+i,p.kvBits);
    score = wm_sum(score);
    if (lane == 0) out[row] = score / sqrt(float(p.width));
}

WM_KERNEL(wm_softmax) {
    uint count=wm_visible(p);
    uint start = row * count;
    float peak = -3.4028234e38f;
    for (uint i=lane; i<count; i+=WM_LANES) peak = fmax(peak, x[start+i]);
    peak = wm_max(peak);
    float sum = 0;
    for (uint i=lane; i<count; i+=WM_LANES) {
        float v = exp(x[start+i]-peak);
        out[start+i] = v;
        sum += v;
    }
    sum = wm_sum(sum);
    for (uint i=lane; i<count; i+=WM_LANES) out[start+i] /= sum;
}

WM_KERNEL(wm_mix) {
    uint count=wm_visible(p), first=p.position+1-count;
    uint h = row / p.width;
    uint v = (h / p.headsPerKV) * p.width + row % p.width;
    float sum = 0;
    for (uint i=lane; i<count; i+=WM_LANES) {
        uint key=p.indexed==WM_SELECTED_KEYS && first ? uint(wm_float(w[i])) : first+i;
        sum += x[h*count+i] * wm_kv(y,wm_slot(key,p)*p.stride+v,p.kvBits);
    }
    sum = wm_sum(sum);
    if (lane == 0) out[row] = sum;
}

WM_KERNEL(wm_add) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i] = x[i]+y[p.stride ? i%p.stride : i];
}

WM_KERNEL(wm_gate) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i] = x[i] * y[i] / (1.0f+exp(-x[i]));
}
