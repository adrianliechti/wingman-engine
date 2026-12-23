// Each lane advances the history for its own channels. The ring is
// separate from the output rows and survives partial prompt chunks.
WM_KERNEL(wm_convolution_causal) {
    WM_DEVICE float *history=out+p.state;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        for (uint t=0;t<p.batch;t++) {
            uint pos=p.position+t;
            float input=x[t*p.xStep+i];
            float v=input*y[4*i+3];
            for (uint j=1;j<=3 && j*p.stride<=pos;j++) {
                uint slot=(pos-j*p.stride)%(3*p.stride);
                v+=history[slot*p.width+i]*y[4*i+3-j];
            }
            history[(pos%(3*p.stride))*p.width+i]=input;
            if (p.undo && t+1<p.batch) {
                for (uint j=0;j<3*p.stride && j<=pos;j++) {
                    uint k=j*p.width+i;
                    history[(t+1)*p.undo+k]=history[k];
                }
            }
            out[t*p.outStep+i]=wm_silu_f(v);
        }
    }
}

#if defined(__CUDACC__) || defined(__METAL_VERSION__)
// Qwen's lexical convolution skips two rows between taps. Each of the
// three interleaved sequences owns disjoint ring slots. Only its first
// tile reads the old history and writes the final three samples. Later
// tiles can read all their inputs directly from x.
template<uint Stride>
WM_INLINE void wm_conv_strip(WM_DEVICE float *out, WM_DEVICE const float *x, float4 taps,
                             wm_params p, uint i, uint tile) {
    uint start=tile/Stride*(8*Stride)+tile%Stride;
    if (start>=p.batch) return;
    WM_DEVICE float *ring=out+p.state+i;
    float prev[3];
    #pragma unroll
    for (uint j=0;j<3;j++) {
        uint lag=(j+1)*Stride;
        prev[j]=tile>=Stride ? x[(start-lag)*p.xStep+i] : p.position+start>=lag ?
            ring[((p.position+start-lag)%(3*Stride))*p.width] : 0.0f;
    }
    #pragma unroll
    for (uint j=0;j<8;j++) {
#ifdef __METAL_VERSION__
        // Preserve the serial kernel's rounding after each tap.
        #pragma clang fp contract(off) reassociate(off)
#endif
        uint t=start+j*Stride;
        if (t>=p.batch) break;
        float raw=x[t*p.xStep+i];
#ifdef __CUDACC__
        float v=__fmul_rn(raw,taps.w);
        v=fmaf(prev[0],taps.z,v);
        v=fmaf(prev[1],taps.y,v);
        v=fmaf(prev[2],taps.x,v);
#else
        float v=raw*taps.w;
        v=fma(prev[0],taps.z,v);
        v=fma(prev[1],taps.y,v);
        v=fma(prev[2],taps.x,v);
#endif
        out[t*p.outStep+i]=wm_silu_f(v);
        prev[2]=prev[1]; prev[1]=prev[0]; prev[0]=raw;
    }
    if (tile<Stride) {
        uint last=start+(p.batch-1-start)/Stride*Stride;
        #pragma unroll
        for (uint j=0;j<3;j++) {
            uint t=last-j*Stride;
            ring[((p.position+t)%(3*Stride))*p.width]=x[t*p.xStep+i];
        }
    }
}
#endif
