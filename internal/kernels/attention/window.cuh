// Calibrated FP4 activations are sensitive to small attention errors.
// Keep one sliding row for four query heads on chip. Match the four
// partial dots from wm_attention_score_gqa, the warp-ordered softmax sum
// and finally the eight value sums from wm_attention_mix_decode_gqa.
template<bool Tree=false>
__global__ void wm_attention_window(float *out,const float *q,const float *keys,const float *values,
                               wm_params p,uint step,const wm_tree *tree=nullptr) {
    constexpr uint Heads=4;
    __shared__ union { float scores[Heads][2048]; float4 parts[8][Heads][32]; } a;
    __shared__ float peaks[Heads][8], denom[Heads];
    uint lane=threadIdx.x,warp=threadIdx.y,tid=warp*32+lane;
    uint h=blockIdx.x*Heads,t=blockIdx.y,g=lane%8;
    p.position+=Tree ? tree->depth[t] : t;
    uint count=wm_visible(p), first=p.position+1-count;
    uint kv=(h/p.headsPerKV)*128;
    const uint mask=0xffu<<(lane/8*8);
    float query[Heads][16], peak[Heads];
    #pragma unroll
    for (int j=0;j<Heads;j++) {
        peak[j]=-3.4028234e38f;
        #pragma unroll
        for (int u=0;u<16;u++) query[j][u]=q[t*p.xStep+(h+j)*128+u*8+g];
    }
    // Eight lanes cooperate on each dot product.
    uint slot=wm_slot(first+tid/8,p);
    #pragma unroll 1
    for (uint i=tid/8; i<count; i+=32) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        float v[16];
        #pragma unroll
        for (int u=0;u<16;u++) v[u]=keys[slot*p.stride+kv+8*u+g];
        #pragma unroll
        for (int j=0;j<Heads;j++) {
            float b[4]={};
            #pragma unroll
            for (int u=0;u<16;u++) b[u%4]+=query[j][u]*v[u];
            float dot=(b[0]+b[2])+(b[1]+b[3]);
            #pragma unroll
            for (int d=4;d>0;d/=2) dot+=__shfl_xor_sync(mask,dot,d);
            dot/=sqrtf(128.f);
            if (!g) a.scores[j][i]=dot;
            peak[j]=fmaxf(peak[j],dot);
        }
        slot+=32;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
    // Keep softmax in the order used by the unfused kernels.
    #pragma unroll
    for (int j=0;j<Heads;j++) {
        float best=wm_max(peak[j]);
        if (!lane) peaks[j][warp]=best;
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<Heads;j++) {
        float best=wm_max(lane<8?peaks[j][lane]:-3.4028234e38f);
        for (uint i=tid;i<count;i+=256) a.scores[j][i]=expf(a.scores[j][i]-best);
    }
    __syncthreads();
    if (warp<Heads) {
        float sum=0;
        #pragma unroll 8
        for (uint i=lane;i<count;i+=32) sum+=a.scores[warp][i];
        sum=wm_sum(sum);
        if (!lane) denom[warp]=sum;
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<Heads;j++)
        for (uint i=tid;i<count;i+=256) a.scores[j][i]/=denom[j];
    __syncthreads();
    // The scores are dead before the eight partial sums overwrite them.
    float4 acc[Heads]={};
    slot=wm_slot(first+warp,p);
    #pragma unroll 4
    for (uint i=warp; i<count; i+=8) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        float4 v=*reinterpret_cast<const float4 *>(values+slot*p.stride+kv+lane*4);
        #pragma unroll
        for (int j=0;j<Heads;j++) {
            float z=a.scores[j][i];
            acc[j].x+=v.x*z; acc[j].y+=v.y*z;
            acc[j].z+=v.z*z; acc[j].w+=v.w*z;
        }
        slot+=8;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<Heads;j++) a.parts[warp][j][lane]=acc[j];
    __syncthreads();
    if (warp<Heads) {
        float4 sum=a.parts[0][warp][lane];
        #pragma unroll
        for (uint j=1;j<8;j++) {
            float4 v=a.parts[j][warp][lane];
            sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
        }
        *reinterpret_cast<float4 *>(out+t*step+(h+warp)*128+lane*4)=sum;
    }
}
