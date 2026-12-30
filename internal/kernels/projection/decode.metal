// Compute up to four rows per SIMD group. Rows can be consecutive (dense),
// a pair of gate/up projections, or the four streams of a mixer.
// For a group with scale s and bias b the dot is s*dot(q,x)+b*sum(x).
// Divide x by the nibble place values once and use masked nibbles directly.
template<uint Tokens, uint Rows=4>
inline void wm_affine_tile(device const uint *w, device const float *x,
                           uint4 rows, constant wm_params &p, uint lane,
                           thread float4 (&sums)[Tokens]) {
    const float4 shift=float4(1.0f,1.0f/16,1.0f/256,1.0f/4096);
    const uint4 masks=uint4(15,240,3840,61440);
    uint4 start=rows*(p.width/8);
    for (uint i=lane;i<p.width/8;i+=32) {
        float4 a[Tokens], b[Tokens];
        float total[Tokens];
        #pragma unroll
        for (uint t=0;t<Tokens;t++) {
            device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.xStep);
            a[t]=v[2*i];
            b[t]=v[2*i+1];
            total[t]=dot(a[t]+b[t],float4(1.0f));
            a[t]*=shift;
            b[t]*=shift;
        }
        #pragma unroll
        for (uint j=0;j<Rows;j++) {
            uint index=start[j]+i;
            uint word=w[index];
            wm_affine params=wm_affine4(w,index,p);
            float4 lo=float4(uint4(word)&masks), hi=float4(uint4(word>>16)&masks);
            #pragma unroll
            for (uint t=0;t<Tokens;t++) {
                float q=dot(a[t],lo)+dot(b[t],hi);
                sums[t][j]+=q*params.scale+total[t]*params.bias;
            }
        }
    }
}

inline float4 wm_affine_rows(device const uint *w, device const float *x,
                             uint4 rows, constant wm_params &p, uint lane) {
    float4 sums[1]={};
    wm_affine_tile<1>(w,x,rows,p,lane,sums);
    return sums[0];
}

inline float4 wm_sum4(float4 values) {
    return float4(simd_sum(values.x),simd_sum(values.y),simd_sum(values.z),simd_sum(values.w));
}

// One NVFP4 scale covers two consecutive words. Reuse the same input
// vector across output rows and apply the tensor scale once.
template<uint Rows>
inline float4 wm_nv_rows(device const uint *w, device const float *x,
                         uint first, constant wm_params &p, uint lane) {
    // Match the FP32 sum produced by the bit decoder on Apple silicon.
    // Accumulate the low halves of both words before their high halves.
    #pragma clang fp reassociate(off)
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    device const uchar *scales=reinterpret_cast<device const uchar *>(w+p.elements/8);
    float4 sums=0.0f;
    #pragma unroll (4/Rows)
    for (uint i=lane;i<p.width/16;i+=32) {
        float4 a=v[4*i], b=v[4*i+1], c=v[4*i+2], d=v[4*i+3];
        #pragma unroll
        for (uint j=0;j<Rows;j++) {
            uint idx=(first+j)*(p.width/16)+i;
            uint2 word=reinterpret_cast<device const uint2 *>(w)[idx];
            float q=dot(a,wm_e2m1_lookup(word.x))+dot(c,wm_e2m1_lookup(word.y))
                   +dot(b,wm_e2m1_lookup(word.x>>16))+dot(d,wm_e2m1_lookup(word.y>>16));
            sums[j]+=wm_e4m3(scales[idx])*q;
        }
    }
    return wm_sum4(sums)*wm_float(w[p.elements/8+p.elements/64]);
}

kernel void wm_projection_dense_4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=p.first+group.y, r=group.x*4;
    float4 y=p.format==WM_NVFP4 ? wm_nv_rows<4>(w,x+t*p.xStep,r,p,lane)
                                : wm_sum4(wm_affine_rows(w,x+t*p.xStep,r+uint4(0,1,2,3),p,lane));
    if (!lane) {
        uint dst=t*p.outStep+wm_slot(p.position+t,p)*p.stride+r;
        *reinterpret_cast<device float4 *>(out+dst)=y;
    }
}

// A Muse key or value projection has only 256 rows. Give each row
// its own SIMD group to keep more cores busy during single-token decode.
kernel void wm_projection_dense_narrow(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    x+=p.first*p.xStep;
    float y;
    if (p.format==WM_NVFP4) {
        y=wm_nv_rows<1>(w,x,r,p,lane).x;
    } else {
        float4 sums[1]={};
        wm_affine_tile<1,1>(w,x,uint4(r),p,lane,sums);
        y=simd_sum(sums[0].x);
    }
    if (!lane) out[p.first*p.outStep+wm_slot(p.position+p.first,p)*p.stride+r]=y;
}

// Reuse each packed weight across the anchor and all proposed tokens.
template<uint Tokens>
inline void wm_projection_dense_block(device float *out, device const float *x, device const uint *w,
                             constant wm_params &p, uint group, uint lane) {
    uint row=4*group;
    float4 sums[Tokens]={};
    wm_affine_tile<Tokens>(w,x+p.first*p.xStep,row+uint4(0,1,2,3),p,lane,sums);
    #pragma unroll
    for (uint i=0;i<Tokens;i++) {
        float4 y=wm_sum4(sums[i]);
        if (!lane) {
            uint t=p.first+i;
            uint dst=t*p.outStep+wm_slot(p.position+t,p)*p.stride+row;
            *reinterpret_cast<device float4 *>(out+dst)=y;
        }
    }
}

#define WM_PROJECT_BLOCK(name, n) \
kernel void name( \
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
    wm_projection_dense_block<n>(out,x,w,p,group,lane); \
}
WM_PROJECT_BLOCK(wm_projection_dense_block2, 2)
WM_PROJECT_BLOCK(wm_projection_dense_block3, 3)
WM_PROJECT_BLOCK(wm_projection_dense_block4, 4)
#undef WM_PROJECT_BLOCK
