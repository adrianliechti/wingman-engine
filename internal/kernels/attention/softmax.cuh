// Long verification rows no longer fit in shared memory. Let all warps
// find the peak and write the result. One warp keeps the original sum
// order. Recomputing exp is cheaper than writing and rereading a full
// row of intermediate probabilities on the Spark.
__global__ void __launch_bounds__(1024) wm_attention_softmax_long(
        float *out,const float *x,wm_params p,const wm_tree *tree) {
    wm_decode_params(p);
    __shared__ float peaks[32], total;
    uint tid=threadIdx.x, lane=tid%32, t=blockIdx.y;
    p.position+=tree ? tree->depth[t] : t;
    uint count=wm_visible(p);
    x+=t*p.xStep+blockIdx.x*count;
    out+=t*p.outStep+blockIdx.x*count;
    float peak=-3.4028234e38f;
    #pragma unroll 16
    for (uint i=tid;i<count;i+=blockDim.x) peak=fmaxf(peak,x[i]);
    peak=wm_max(peak);
    if (!lane) peaks[tid/32]=peak;
    __syncthreads();
    peak=wm_max(lane<blockDim.x/32 ? peaks[lane] : -3.4028234e38f);
    if (tid<32) {
        float sum=0;
        #pragma unroll 16
        for (uint i=lane;i<count;i+=32) sum+=expf(x[i]-peak);
        sum=wm_sum(sum);
        if (!tid) total=sum;
    }
    __syncthreads();
    #pragma unroll 16
    for (uint i=tid;i<count;i+=blockDim.x) out[i]=expf(x[i]-peak)/total;
}

// Long rows previously read and wrote the entire probability array twice.
// Keep exponentials on chip. The final warp visits them in the original
// order so an unchanged attention row stays bitwise stable.
template<int Items,bool Compact=false>
__global__ void wm_attention_softmax_block(float *out,const float *x,wm_params p,
                                const float *blocks=nullptr,uint pitch=0) {
    wm_decode_params(p);
    __shared__ float values[Items*256], peaks[8], sum;
    constexpr uint Stripes=WM_QWEN_BUDGET/(32*4);
    __shared__ uint masks[Compact ? Stripes*8 : 1];
    uint tid=threadIdx.x, lane=tid%32, t=blockIdx.y;
    p.position+=t;
    uint count=wm_visible(p);
    if (Compact) count=WM_QWEN_BUDGET+count%4;
    x+=t*p.xStep+blockIdx.x*count;
    out+=t*p.outStep+blockIdx.x*count;
    float local[Items], best=-3.4028234e38f;
    #pragma unroll
    for (uint i=0;i<Items;i++) {
        uint k=tid+256*i;
        local[i]=k<count ? x[k] : -3.4028234e38f;
        best=fmaxf(best,local[i]);
    }
    if (Compact) {
        // The original position determines which four lanes add a
        // selected block. Build 32-block masks in parallel with the
        // first pass so the final warp only visits its own values.
        #pragma unroll
        for (uint s=tid/32;s<Stripes;s+=8) {
            uint group=uint(blocks[t*pitch+s*32+lane])/4%8;
            #pragma unroll
            for (uint j=0;j<8;j++) {
                uint mask=__ballot_sync(0xffffffff,group==j);
                if (!lane) masks[s*8+j]=mask;
            }
        }
    }
    best=wm_max(best);
    if (!lane) peaks[tid/32]=best;
    __syncthreads();
    best=wm_max(lane<8 ? peaks[lane] : -3.4028234e38f);
    #pragma unroll
    for (uint i=0;i<Items;i++) {
        local[i]=expf(local[i]-best);
        values[tid+256*i]=local[i];
    }
    __syncthreads();
    if (tid<32) {
        float v=0;
        if (Compact) {
            // Increasing stripe and bit order preserve the dense sum.
            for (uint s=0;s<Stripes;s++) {
                uint mask=masks[s*8+tid/4];
                while (mask) {
                    uint block=s*32+__ffs(mask)-1;
                    v+=values[block*4+tid%4];
                    mask&=mask-1;
                }
            }
            uint k=WM_QWEN_BUDGET+tid%4;
            if (k<count && uint(blocks[t*pitch+k/4])%32==tid/4*4) v+=values[k];
        } else {
            #pragma unroll 8
            for (uint k=tid;k<count;k+=32) v+=values[k];
        }
        v=wm_sum(v);
        if (!tid) sum=v;
    }
    __syncthreads();
    #pragma unroll
    for (uint i=0;i<Items;i++) {
        uint k=tid+256*i;
        if (k<count) out[k]=local[i]/sum;
    }
}
