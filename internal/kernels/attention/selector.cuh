// Four index heads share a 128-element key. Qwen scores four-token
// blocks and Mistral scores individual keys with a learned head weight.
// Reuse each key across four rows, preserving the decode reduction.
template<bool Blocks>
__global__ void wm_attention_index_warp(float *out,const float *q,const float *keys,
                                 const float *weight,wm_params p) {
    uint first=blockIdx.y*4, key=blockIdx.x*8+threadIdx.y;
    uint end=(p.position+min(p.batch,first+4))/(Blocks ? 4 : 1);
    if (end<=p.stride || key>=end) return;
    uint lane=threadIdx.x;
    float k[4], score[4]={};
    #pragma unroll
    for (uint i=0;i<4;i++) k[i]=keys[key*128+i*32+lane];
    #pragma unroll
    for (uint h=0;h<4;h++) {
        #pragma unroll
        for (uint r=0;r<4;r++) {
            uint t=min(p.batch-1,first+r);
            float dot=0;
            #pragma unroll
            for (uint i=0;i<4;i++) dot+=q[t*p.xStep+h*128+i*32+lane]*k[i];
            score[r]+=(Blocks ? 1.0f : weight[t*p.wStep+h])*fmaxf(0.f,wm_sum(dot));
        }
    }
    if (!lane) {
        #pragma unroll
        for (uint r=0;r<4;r++) {
            uint t=first+r, count=(p.position+t+1)/(Blocks ? 4 : 1);
            if (t<p.batch && count>p.stride && key<count)
                out[t*p.outStep+key]=Blocks ? score[r]/sqrtf(128.f) : score[r];
        }
    }
}

// A sortable score, including the negative half of the float range.
// Both signed zeros belong to the same tie.
__device__ inline uint wm_ordinal(float value) {
    uint bits=value==0 ? 0u : __float_as_uint(value);
    return bits^(bits>>31 ? 0xffffffffu : 0x80000000u);
}

// One CTA per token. Find the score of the last selected key one byte
// at a time. The final rank is how many ties to keep in causal order.
template<int Stop>
__device__ __forceinline__ uint2 wm_cuda_cutoff(const float *scores,uint count,uint need) {
    __shared__ uint bins[256], cutoff, ties;
    uint tid=threadIdx.x, warp=tid/32, lane=tid%32;
    uint prefix=0, mask=0;
    #pragma unroll
    for (int shift=24;shift>=Stop;shift-=8) {
        bins[tid]=0;
        __syncthreads();
        for (uint i=tid;i<count;i+=256) {
            uint v=wm_ordinal(scores[i]);
            if ((v&mask)==prefix) atomicAdd(bins+((v>>shift)&255),1u);
        }
        __syncthreads();
        if (!warp) {
            uint base=255-lane*8, votes=0;
            #pragma unroll
            for (uint j=0;j<8;j++) votes+=bins[base-j];
            uint sum=votes;
            #pragma unroll
            for (uint j=1;j<32;j*=2) {
                uint prev=__shfl_up_sync(0xffffffff,sum,j);
                if (lane>=j) sum+=prev;
            }
            if (sum>=need && sum-votes<need) {
                uint rank=need-(sum-votes);
                for (uint j=0;j<8;j++) {
                    if (rank<=bins[base-j]) {
                        ties=rank;
                        cutoff=prefix|((base-j)<<shift);
                        break;
                    }
                    rank-=bins[base-j];
                }
            }
        }
        __syncthreads();
        prefix=cutoff;
        need=ties;
        mask|=255u<<shift;
        __syncthreads();
    }
    return make_uint2(prefix,need);
}

// The same prefix counts give the stable position of each selected
// block. Emit its first key directly when attention consumes a list.
template<bool Blocks,bool List=false>
__global__ void wm_attention_select_radix(float *out,const float *scores,wm_params p,const uint2 *cutoffs=nullptr) {
    wm_decode_params(p);
    const uint t=blockIdx.x, count=(p.position+t+1)/(Blocks ? 4 : 1);
    out+=t*p.outStep;
    if (count<=p.stride) {
        if (Blocks) for (uint i=threadIdx.x;i<=count;i+=256) out[i]=List ? float(i*4) : 1.f;
        return;
    }
    // A partial four-token group is always visible.
    if (Blocks && threadIdx.x==0) {
        if (List) out[p.stride]=float(count*4);
        else out[count]=1.f;
    }
    scores+=t*p.xStep;
    uint2 cutoff=cutoffs ? cutoffs[t] : make_uint2(0,0);
    if (!cutoff.y) cutoff=wm_cuda_cutoff<0>(scores,count,p.stride);
    uint prefix=cutoff.x, need=cutoff.y;
    __shared__ uint bins[16];
    uint tid=threadIdx.x, warp=tid/32, lane=tid%32;
    uint nAbove=0, nEqual=0;
    for (uint first=0;first<count;first+=256) {
        uint i=first+tid;
        uint v=i<count ? wm_ordinal(scores[i]) : 0;
        uint above=__ballot_sync(0xffffffff,v>prefix), equal=__ballot_sync(0xffffffff,v==prefix);
        if (!lane) {
            bins[warp]=__popc(above);
            bins[8+warp]=__popc(equal);
        }
        __syncthreads();
        uint strict=nAbove+__popc(above&((1u<<lane)-1)), same=nEqual+__popc(equal&((1u<<lane)-1));
        #pragma unroll
        for (uint w=0;w<8;w++) {
            if (warp>w) { strict+=bins[w]; same+=bins[8+w]; }
            nAbove+=bins[w];
            nEqual+=bins[8+w];
        }
        bool take=v>prefix || (v==prefix && same<need);
        if (Blocks && !List) {
            if (i<count) out[i]=take ? 1.f : 0.f;
        } else if (take) out[strict+min(same,need)]=float(Blocks ? i*4 : i);
        __syncthreads();
    }
}
