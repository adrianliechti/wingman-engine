// Return a lane's partial dot product. Decode and the two routed expert
// projections take this path. Dense prompt projections use a tiled GEMM.
WM_INLINE float wm_dot(WM_DEVICE const uint *w, WM_DEVICE const float *x,
                       uint base, wm_params p, uint tid) {
#if defined(__METAL_VERSION__)
    if (p.format == 1 && p.width%4 == 0) {
        device const float4 *in4 = reinterpret_cast<device const float4 *>(x);
        device const uint2 *bf = reinterpret_cast<device const uint2 *>(w+base/2);
        float4 sum=0.0f;
        // Overlap loads on long BF16 rows while keeping the same lane sums.
        #pragma unroll 8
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
    // Both expert layouts store a global factor per matrix. Only the
    // interleaved Inkling layout selects its specialized gate activation.
    bool expertNV = p.format==WM_EXPERT_NVFP4 || p.format==WM_ROUTED_NVFP4;
    if (p.format==WM_MXFP4 || p.format==WM_NVFP4 || expertNV) {
        float outer=expertNV ? wm_nv_factor(w,base,p.elements) : 0.f;
#if defined(__METAL_VERSION__)
        device const float4 *v=reinterpret_cast<device const float4 *>(x);
        float4 lo=0, hi=0;
#else
        float acc=0;
#endif
        for (uint i=tid;i<p.width/8;i+=WM_LANES) {
            uint idx=base/8+i, code=w[idx];
            uint exponent=(w[p.elements/8+idx/16]>>(8*((idx/4)%4)))&255u;
            float scale=expertNV ? outer*wm_nv_block(w,idx*8,p.elements) :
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

WM_KERNEL(wm_projection_dense) {
    float v=wm_sum(wm_dot(w,x,row*p.width,p,lane));
    if (lane == 0) out[wm_slot(p.position,p) * p.stride + row] = v;
}
