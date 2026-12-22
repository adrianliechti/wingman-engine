// Pack four query heads per token and one row per candidate. The same
// launch bounds the key norms for the FP32 cutoff check. Both buffers
// are temporary, leaving the stored index keys at full precision.
__global__ void wm_attention_index_pack(uint4 *packed,float *bounds,const float *q,const float *keys,
                              uint queries,uint count) {
    uint lane=threadIdx.x, warp=threadIdx.y;
    __shared__ float peaks[8];
    float high=0;
    for (uint i=blockIdx.x*8+warp;i<queries+count;i+=256*8) {
        const float *row=i<queries ? q+i*128 : keys+(i-queries)*128;
        auto v=reinterpret_cast<const float2 *>(row+(lane/4)*16+2*(lane%4));
        float2 a=v[0],b=v[4];
        uint2 x=wm_bf_planes(a), y=wm_bf_planes(b);
        packed[i*32+lane]=make_uint4(x.x,y.x,x.y,y.y);
        if (i>=queries) high=fmaxf(high,wm_sum(a.x*a.x+a.y*a.y+b.x*b.x+b.y*b.y));
    }
    if (!lane) peaks[warp]=high;
    __syncthreads();
    if (!warp) {
        high=wm_max(peaks[lane%8]);
        if (!lane) bounds[blockIdx.x]=high;
    }
}

// A warp scores eight tokens against sixteen keys. Keep the high product
// and both first-order residuals. Four adjacent heads belong to one
// token and reduce to one score after the per-head ReLU.
template<bool Blocks>
__global__ void wm_attention_index_matrix(float *__restrict__ out,const uint4 *__restrict__ query,
                                const uint4 *__restrict__ keys,const float *weight,wm_params p) {
    uint row=(blockIdx.z*gridDim.x+blockIdx.x)*8, col=(blockIdx.y*4+threadIdx.y)*16;
    if (row>=p.batch) return;
    uint last=(p.position+row+8)/(Blocks ? 4 : 1);
    if (col>=last || last<=p.stride) return;
    uint l=threadIdx.x%4, g=threadIdx.x/4;
    float sum[2][2][4]={};
    #pragma unroll
    for (uint k=0;k<8;k++) {
        uint4 a[2],b[2],x[2];
        #pragma unroll
        for (uint i=0;i<2;i++) {
            uint z=((row+g)*4+2*i)*32+k*4+l;
            a[i]=query[z];
            b[i]=query[z+32];
            x[i]=keys[min(col+i*8+g,last-1)*32+k*4+l];
        }
        #pragma unroll
        for (uint i=0;i<2;i++) {
            #pragma unroll
            for (uint j=0;j<2;j++) {
                wm_mma_bf(sum[i][j],a[i].z,b[i].z,a[i].w,b[i].w,x[j].x,x[j].y);
                wm_mma_bf(sum[i][j],a[i].x,b[i].x,a[i].y,b[i].y,x[j].z,x[j].w);
                wm_mma_bf(sum[i][j],a[i].x,b[i].x,a[i].y,b[i].y,x[j].x,x[j].y);
            }
        }
    }
    // A lane owns one query and four keys. The two MMA fragments
    // each contain adjacent heads, so both pair sums stay in registers.
    uint t=row+g;
    uint count=(p.position+t+1)/(Blocks ? 4 : 1);
    if (count<=p.stride) return;
    #pragma unroll
    for (uint j=0;j<2;j++) {
        #pragma unroll
        for (uint u=0;u<2;u++) {
            uint key=col+8*j+2*l+u;
            float pair[2];
            #pragma unroll
            for (uint i=0;i<2;i++) {
                float a=fmaxf(0.f,sum[i][j][u]);
                float b=fmaxf(0.f,sum[i][j][u+2]);
                if (!Blocks) {
                    a*=weight[t*p.wStep+2*i];
                    b*=weight[t*p.wStep+2*i+1];
                }
                // Keep Mistral's signed head products separately rounded.
                pair[i]=__fadd_rn(a,b);
            }
            float score=pair[0]+pair[1];
            if (key<count) out[t*p.outStep+key]=Blocks ? score/sqrtf(128.f) : score;
        }
    }
}

// The score buffer feeds only the selector. Recompute every possible
// boundary candidate with its original FP32 kernel before resolving ties.
// For a BF16 high part the relative error u is 2^-8. The two residual
// roundings and omitted product cost about 3*u^2. Use 16*u^2 to cover
// both sides of the cutoff and FP32 accumulation. Cauchy-Schwarz bounds
// absolute dot error even when a head nearly cancels.
template<bool Blocks>
__global__ void wm_attention_index_refine(float *scores,const float *q,const float *keys,const float *weight,
                                const float *bounds,wm_params p,uint2 *cutoffs) {
    uint t=blockIdx.x, tid=threadIdx.x, lane=tid%32;
    p.position+=t;
    uint count=(p.position+1)/(Blocks ? 4 : 1);
    if (count<=p.stride) return;
    scores+=t*p.outStep;
    q+=t*p.xStep;
    if (!Blocks) weight+=t*p.wStep;
    constexpr uint Capacity=1024;
    __shared__ float peaks[8], values[Capacity];
    __shared__ uint above, size;
    if (!tid) above=size=0;
    float high=wm_max(bounds[tid]);
    if (!lane) peaks[tid/32]=high;
    __syncthreads();
    high=wm_max(peaks[lane%8]);
    float norm=0;
    #pragma unroll
    for (uint h=0;h<4;h++) {
        float4 v=reinterpret_cast<const float4 *>(q)[h*32+lane];
        float s=wm_sum(v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w);
        norm+=sqrtf(s)*(Blocks ? 1.f/sqrtf(128.f) : fabsf(weight[h]));
    }
    float margin=0x1p-12f*norm*sqrtf(high)+1.e-28f;
    uint prefix=wm_cuda_cutoff<16>(scores,count,p.stride).x;
    float low=wm_m_cutoff(prefix)-margin, top=wm_m_cutoff(prefix|65535u)+margin;
    // Retain the exact boundary scores locally. Scores above this band
    // already own a place, so only the remaining ranks need a cutoff.
    uint higher=0;
    for (uint base=tid-lane;base<count;base+=256) {
        uint i=base+lane;
        float v=i<count ? scores[i] : 0.f;
        uint candidates=__ballot_sync(0xffffffff,i<count && v>=low && v<=top);
        higher+=__popc(__ballot_sync(0xffffffff,i<count && v>top));
        while (candidates) {
            uint key=base+__ffs(candidates)-1;
            if (Blocks) wm_attention_index_score_body(scores,q,keys,nullptr,p,key,lane);
            else wm_attention_mistral_index_body(scores,q,keys,(const uint *)weight,p,key,lane);
            if (!lane) {
                uint slot=atomicAdd(&size,1u);
                if (slot<Capacity) values[slot]=scores[key];
            }
            candidates&=candidates-1;
        }
    }
    if (!lane) atomicAdd(&above,higher);
    __syncthreads();
    // A valid cutoff always keeps at least one tie. A zero tie count
    // asks the selector to scan the full row, e.g. on a broad plateau.
    uint2 cutoff={};
    uint need=p.stride-above;
    if (need && need<=size && size<=Capacity) {
        cutoff=wm_cuda_cutoff<0>(values,size,need);
        float score=wm_m_cutoff(cutoff.x);
        if (!(score>=low && score<=top)) cutoff.y=0;
    }
    if (!tid) cutoffs[t]=cutoff;
}

template<bool Blocks>
static const uint2 *wm_index_prompt(cudaStream_t stream,float *out,const float *q,const float *keys,
                                    const float *weight,wm_params p,uint count,uint *scratch,int l2) {
    uint queries=p.batch*4;
    auto packed=(uint4 *)scratch;
    auto bounds=(float *)(packed+(queries+count)*32);
    wm_attention_index_pack<<<256,dim3(32,8),0,stream>>>(packed,bounds,q,keys,queries,count);
    // Short histories stay in cache as a row of queries walks all keys.
    // Once the keys alone fill half of L2, reuse each 64-key tile across
    // adjacent query batches before loading the next one.
    uint rows=p.batch/8;
    uint reuse=size_t(count)*128*sizeof(float)*2>=size_t(l2) ? std::min(rows,32u) : 1u;
    dim3 grid(reuse,(count+63)/64,(rows+reuse-1)/reuse);
    wm_attention_index_matrix<Blocks><<<grid,dim3(32,4),0,stream>>>(
        out,packed,packed+queries*32,weight,p);
    // The packed queries are dead after the matrix kernel. Reuse their
    // storage through the next selection on this stream.
    auto cutoffs=reinterpret_cast<uint2 *>(scratch);
    wm_attention_index_refine<Blocks><<<p.batch,256,0,stream>>>(out,q,keys,weight,bounds,p,cutoffs);
    return cutoffs;
}
