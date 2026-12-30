// OCP E2M1 codes, two per byte. The shared E8M0 scale applies to 32 values.
WM_INLINE float wm_mx(uint code, float scale) {
    uint mag=code&7u;
    float f=mag<4 ? float(mag)*0.5f : float(2+(mag&1u))*float(1u<<((mag-4)/2));
    return (code&8u ? -f : f)*scale;
}
#if defined(__CUDACC__)
#ifdef WM_SM12_FP4
#include <cuda_fp4.h>
#endif
// E2M1 values are exact in half. Apply the block scale in FP32, just
// as in the scalar path, before rounding or accumulating either value.
__device__ __forceinline__ float2 wm_mx_pair(uint codes,float scale) {
#ifdef WM_SM12_FP4
    __half2 pair=__nv_cvt_fp4x2_to_halfraw2((unsigned char)codes,__NV_E2M1);
    float2 f=__half22float2(pair);
    return make_float2(f.x*scale,f.y*scale);
#else
    return make_float2(wm_mx(codes,scale),wm_mx(codes>>4,scale));
#endif
}
#endif

WM_INLINE float wm_e4m3(uint v) {
    return v<8 ? float(v)*(1.0f/512) : wm_float((v<<20)+(120u<<23));
}
WM_INLINE float wm_nv_block(WM_DEVICE const uint *w,uint i,uint elements) {
    uint v=(w[elements/8+i/64]>>(8*((i/16)%4)))&255u;
    return wm_e4m3(v);
}
WM_INLINE float wm_nv_scale(WM_DEVICE const uint *w,uint i,uint elements) {
    return wm_nv_block(w,i,elements)*wm_float(w[elements/8+elements/64]);
}
WM_INLINE float wm_nv_factor(WM_DEVICE const uint *w,uint i,uint elements) {
    uint factors=elements/8+elements/64;
    return wm_float(w[factors+1+i/w[factors]]);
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

// Short dense projections reuse this 64-byte table across the whole
// SIMD group. Keep the signed zero and apply the block scale in FP32.
constant float wm_e2m1_values[16]={
    0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,
    -0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f
};

inline float4 wm_e2m1_lookup(uint word) {
    return float4(wm_e2m1_values[word&15u],wm_e2m1_values[(word>>4)&15u],
                  wm_e2m1_values[(word>>8)&15u],wm_e2m1_values[(word>>12)&15u]);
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
