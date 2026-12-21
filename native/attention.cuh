#include "muse_tree.cuh"
// A block stages 32 queries and 64 keys. Each warp updates two
// adjacent 32-key strips, keeping eight query accumulators for each.
__global__ void wm_cuda_scores(float *out,const float *q,const float *keys,
                               const float *mask,wm_params p) {
    __shared__ float data[64][33], query[32][32];
    uint tid=threadIdx.x,lane=tid%32,warp=tid/32;
    uint h=blockIdx.y, t0=blockIdx.z*32;
    uint begin=p.position+t0+1;
    uint k0=blockIdx.x*64+(p.window && begin>p.window ? begin-p.window : 0);
    uint end=p.position+min(t0+32,p.batch);
    if (k0>=end) return;
    uint head=(h/p.headsPerKV)*p.width;
    uint slot=wm_slot(k0,p);
    float scores[8][2]={};
    for (uint d=0;d<p.width;d+=32) {
        #pragma unroll
        for (uint i=0;i<16;i++) {
            uint row=warp+4*i, k=k0+row;
            uint s=slot+row;
            if (p.slots && s>=p.slots) s-=p.slots;
            data[row][lane]=k<end ? wm_kv(keys,s*p.stride+head+d+lane,p.kvBits) : 0.0f;
            if (i<8) {
                uint t=t0+row;
                query[row][lane]=t<p.batch ? q[t*p.xStep+h*p.width+d+lane] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint j=0;j<32;j++) {
            #pragma unroll
            for (uint u=0;u<8;u++) {
                #pragma unroll
                for (uint v=0;v<2;v++) scores[u][v]+=query[warp+4*u][j]*data[lane+32*v][j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint u=0;u<8;u++) {
        uint t=t0+warp+4*u, limit=p.position+t+1;
        uint count=p.window ? min(p.window,limit) : limit;
        uint first=limit-count;
        #pragma unroll
        for (uint v=0;v<2;v++) {
            uint k=k0+lane+32*v;
            if (t<p.batch && k>=first && k<limit) {
                bool skip=p.indexed && mask[t*p.wStep+k/4]==0.0f;
                out[t*p.outStep+h*count+(k-first)]=skip ? -3.4028234e38f : scores[u][v]/sqrtf(float(p.width));
            }
        }
    }
}

// One warp per selected key and KV head. Share the key across the
// eight query heads, keeping wm_score's dot product and lane order.
template<uint Bits>
__global__ void wm_cuda_block_scores(float *out,const float *q,const float *keys,
                                     const float *blocks,wm_params p) {
    uint lane=threadIdx.x, key=blockIdx.x*4+threadIdx.y, kv=blockIdx.y, t=blockIdx.z;
    uint count=WM_QWEN_BUDGET+(p.position+t+1)%4;
    if (key>=count) return;
    uint pos=uint(blocks[t*p.wStep+key/4])+key%4;
    q+=t*p.xStep+kv*8*256;
    float scores[8]={};
    #pragma unroll
    for (uint d=lane;d<256;d+=32) {
        float v=wm_kv(keys,pos*p.stride+kv*256+d,Bits);
        #pragma unroll
        for (uint h=0;h<8;h++) scores[h]+=q[h*256+d]*v;
    }
    #pragma unroll
    for (uint h=0;h<8;h++) {
        float v=wm_sum(scores[h]);
        if (!lane) out[t*p.outStep+(kv*8+h)*count+key]=v*(1.f/16);
    }
}

// A four-channel read stays within one packed word and scale group.
// Both compact prefill kernels use the same aligned KV layout.
template<uint Bits>
__device__ __forceinline__ float4 wm_selected_kv(const float *values,uint base) {
    float4 v;
    if (!Bits) v=*reinterpret_cast<const float4 *>(values+base);
    else {
        uint group=(base/32)*(Bits+1), offset=(base%32)*Bits;
        uint word=__float_as_uint(values[group+1+offset/32])>>(offset%32);
        float scale=values[group];
        constexpr uint mask=(1u<<Bits)-1;
        constexpr float zero=float(mask/2);
        v=make_float4((float(word&mask)-zero)*scale,(float((word>>Bits)&mask)-zero)*scale,
                      (float((word>>(2*Bits))&mask)-zero)*scale,(float((word>>(3*Bits))&mask)-zero)*scale);
    }
    return v;
}

// A tile covers 64 selected keys and the eight heads sharing those keys.
// Each thread accumulates four heads at two positions. Traverse features
// in order so each dot product agrees with the dense prefill kernel.
// Qwen lists four-key blocks. Mistral lists individual absolute keys,
// with two tiles of eight query heads reading the same KV head.
template<bool Individual=false,uint Bits=0>
__global__ void wm_cuda_selected_scores(float *out,const float *q,const float *keys,
                                         const float *blocks,uint pitch,wm_params p) {
    __shared__ float data[64][33], query[8][32];
    uint lane=threadIdx.x,warp=threadIdx.y,t=blockIdx.z,kv=blockIdx.y;
    uint end=p.position+t+1, first=blockIdx.x*64;
    uint count=Individual ? min(end,p.window) : WM_QWEN_BUDGET+end%4;
    if (first>=count) return;
    blocks+=t*pitch;
    q+=t*p.xStep+kv*8*256;
    // Keep offsets in logical channels until the load locates the scale
    // and packed word. Mistral's individual keys share one KV head.
    uint head=Individual ? 0 : kv*256;
    uint indices[8];
    __shared__ uint picks[64];
    if (Individual) {
        uint i=warp*32+lane, k=first+i;
        picks[i]=k>=count ? 0 : (end>count ? uint(blocks[k]) : k)*p.stride;
        __syncthreads();
    } else {
        #pragma unroll
        for (uint i=0;i<8;i++) {
            uint k=first/4+2*i+warp;
            indices[i]=k<(count+3)/4 ? uint(blocks[k])*p.stride : 0;
        }
    }
    float acc[4][2]={};
    for (uint d=0;d<256;d+=32) {
        // Eight lanes cover 32 adjacent features of one key. The
        // four groups in a warp cover the four keys of a Qwen block.
        uint r=lane/8, c=4*(lane%8);
        #pragma unroll
        for (uint i=0;i<8;i++) {
            uint j=8*i+warp*4+r;
            uint base=Individual ? picks[j] : indices[i]+p.stride*r;
            float4 v=first+j<count ? wm_selected_kv<Bits>(keys,base+head+d+c) : make_float4(0,0,0,0);
            data[j][c]=v.x; data[j][c+1]=v.y;
            data[j][c+2]=v.z; data[j][c+3]=v.w;
        }
        #pragma unroll
        for (uint i=0;i<4;i++) {
            uint h=warp*4+i;
            query[h][lane]=q[h*256+d+lane];
        }
        __syncthreads();
        #pragma unroll
        for (uint c=0;c<32;c++) {
            #pragma unroll
            for (uint h=0;h<4;h++) {
                #pragma unroll
                for (uint i=0;i<2;i++) acc[h][i]+=query[warp*4+h][c]*data[lane+32*i][c];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint h=0;h<4;h++) {
        uint row=t*p.outStep+(kv*8+warp*4+h)*count;
        #pragma unroll
        for (uint i=0;i<2;i++) {
            uint k=first+lane+32*i;
            if (k<count) out[row+k]=acc[h][i]*(1.f/16);
        }
    }
}

// A block covers one 256-channel KV head and eight adjacent query heads.
// Each warp accumulates half the channels. This preserves key order and
// loads each value vector once per eight heads, including packed caches.
template<uint Bits>
__device__ __forceinline__ void wm_accumulate_values(float4 (&acc)[8],const float *prob,const float *values,
                                                      uint count,uint key,uint base) {
    float4 v=wm_selected_kv<Bits>(values,base);
    #pragma unroll
    for (uint h=0;h<8;h++) {
        float a=prob[h*count+key];
        acc[h].x+=v.x*a; acc[h].y+=v.y*a;
        acc[h].z+=v.z*a; acc[h].w+=v.w*a;
    }
}

template<bool Individual,uint Bits=0>
__global__ void wm_cuda_selected_values(float *out,const float *prob,const float *values,
                                         const float *list,uint pitch,wm_params p) {
    uint t=blockIdx.y, firstHead=blockIdx.x*8;
    uint channel=threadIdx.y*128+threadIdx.x*4;
    uint offset=firstHead/p.headsPerKV*256+channel;
    uint end=p.position+t+1, count=Individual ? min(end,p.window) : WM_QWEN_BUDGET+end%4;
    float4 acc[8]={};
    list+=t*pitch;
    prob+=t*p.xStep+firstHead*count;
    // Accumulate one full block at a time, then the partial block.
    constexpr uint step=4;
    uint full=Individual ? count-count%step : WM_QWEN_BUDGET;
    #pragma unroll 1
    for (uint i=0;i<full;i+=step) {
        #pragma unroll
        for (uint j=0;j<step;j++) {
            uint k=i+j;
            uint pos=Individual ? (end>count ? uint(list[k]) : k) : uint(list[i/4])+j;
            wm_accumulate_values<Bits>(acc,prob,values,count,k,pos*p.stride+offset);
        }
    }
    for (uint k=full;k<count;k++) {
        uint pos=Individual ? (end>count ? uint(list[k]) : k) : uint(list[k/4])+k%4;
        wm_accumulate_values<Bits>(acc,prob,values,count,k,pos*p.stride+offset);
    }
    #pragma unroll
    for (uint h=0;h<8;h++)
        *reinterpret_cast<float4 *>(out+t*p.outStep+(firstHead+h)*256+channel)=acc[h];
}


// Read adjacent value channels and reuse the vector for eight queries.
// The union of eight consecutive windows spans at most window+7 keys.
__global__ void wm_cuda_values(float *out,const float *prob,const float *values,wm_params p) {
    uint channel=blockIdx.x*128+threadIdx.x*4;
    uint h=channel/p.width, kv=(h/p.headsPerKV)*p.width+channel%p.width;
    uint t0=blockIdx.y*8;
    uint begin=p.position+t0+1;
    uint first=p.window && begin>p.window ? begin-p.window : 0;
    uint end=p.position+min(t0+8,p.batch);
    uint slot=wm_slot(first,p);
    float4 acc[8]={};
    for (uint i=first;i<end;i++) {
        uint base=slot*p.stride+kv;
        if (++slot==p.slots) slot=0;
        float4 v;
        if (!p.kvBits) v=*reinterpret_cast<const float4 *>(values+base);
        else v=make_float4(wm_kv(values,base,p.kvBits),wm_kv(values,base+1,p.kvBits),
                           wm_kv(values,base+2,p.kvBits),wm_kv(values,base+3,p.kvBits));
        #pragma unroll
        for (uint u=0;u<8;u++) {
            uint t=t0+u, limit=p.position+t+1;
            uint count=p.window ? min(p.window,limit) : limit;
            uint start=limit-count;
            if (t<p.batch && i>=start && i<limit) {
                float a=prob[t*p.xStep+h*count+(i-start)];
                acc[u].x+=a*v.x; acc[u].y+=a*v.y;
                acc[u].z+=a*v.z; acc[u].w+=a*v.w;
            }
        }
    }
    #pragma unroll
    for (uint u=0;u<8;u++) {
        uint t=t0+u;
        if (t<p.batch)
            *reinterpret_cast<float4 *>(out+t*p.outStep+channel)=acc[u];
    }
}

// Split a long history among eight warps. Adjacent lanes load adjacent
// channels of the same value row, including when the window wraps.
template<uint Layout=0>
__global__ void wm_cuda_decode_values(float *out,const float *prob,const float *values,wm_params p,
                                       const float *list=nullptr) {
    __shared__ float partial[8][32];
    uint lane=threadIdx.x, warp=threadIdx.y, t=blockIdx.y;
    uint channel=blockIdx.x*32+lane, h=channel/p.width;
    uint kv=(h/p.headsPerKV)*p.width+channel%p.width;
    p.position+=t;
    uint count=wm_visible(p), first=p.position+1-count;
    constexpr bool blocks=Layout==WM_COMPACT_BLOCKS;
    if (blocks) count=WM_QWEN_BUDGET+count%4;
    const float *a=prob+t*p.xStep+h*count;
    float sum=0;
    #pragma unroll 4
    for (uint i=blocks ? warp%4 : warp;i<count;i+=blocks ? 4 : 8) {
        uint key=first+i;
        if (blocks) {
            key=uint(list[t*p.wStep+i/4])+i%4;
            // Preserve the original key modulo eight for the reduction.
            if (key%8!=warp) continue;
        } else if (Layout==WM_SELECTED_KEYS && first) key=uint(list[t*p.wStep+i]);
        float v=a[i];
        if (v!=0) sum+=v*wm_kv(values,wm_slot(key,p)*p.stride+kv,p.kvBits);
    }
    partial[warp][lane]=sum;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (uint j=1;j<8;j++) sum+=partial[j][lane];
        out[t*p.outStep+channel]=sum;
    }
}

// Match the 32-lane score reduction. Do the first one or two butterfly
// stages in registers. A long linear history uses 16 lanes per dot to
// halve the query registers and overlap more independent key reads.
template<bool Tree=false, bool Linear=false>
__global__ void wm_cuda_gqa_scores(float *out,const float *q,const float *keys,wm_params p,const wm_tree *tree=nullptr) {
    constexpr uint Lanes=Linear ? 16 : 8, Columns=128/Lanes, Parts=32/Lanes;
    constexpr int Unroll=Linear ? 4 : 1;
    const uint t=blockIdx.z, h=blockIdx.y*4, lane=threadIdx.x%Lanes;
    const uint mask=((1u<<Lanes)-1)<<(threadIdx.x/Lanes*Lanes);
    p.position+=Tree ? tree->depth[t] : t;
    const uint count=wm_visible(p), first=p.position+1-count;
    uint i=blockIdx.x*(32*Columns)+threadIdx.y*Parts+threadIdx.x/Lanes;
    if (i>=count) return;
    float query[4][Columns];
    #pragma unroll
    for (uint j=0;j<4;j++)
        #pragma unroll
        for (uint c=0;c<Columns;c++) query[j][c]=q[t*p.xStep+(h+j)*128+c*Lanes+lane];
    uint slot=wm_slot(first+i,p), kv=(h/p.headsPerKV)*128;
    #pragma unroll Unroll
    for (uint k=0;k<32 && i<count;k++,i+=Columns) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        float v[Columns];
        #pragma unroll
        for (uint c=0;c<Columns;c++) v[c]=wm_kv(keys,slot*p.stride+kv+c*Lanes+lane,Linear ? 0 : p.kvBits);
        #pragma unroll
        for (uint j=0;j<4;j++) {
            float a[Parts]={};
            #pragma unroll
            for (uint c=0;c<Columns;c++) a[c%Parts]+=query[j][c]*v[c];
            if constexpr (Parts==4) {
                a[0]+=a[2];
                a[1]+=a[3];
            }
            float dot=a[0]+a[1];
            #pragma unroll
            for (int d=Lanes/2;d>0;d/=2) dot+=__shfl_xor_sync(mask,dot,d);
            if (!lane) out[t*p.outStep+(h+j)*count+i]=dot/sqrtf(128.f);
        }
        slot+=Columns;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
}

// Keep the eight ordered partial sums used by wm_cuda_decode_values.
// Four heads share each value vector and each reads its own probabilities.
template<bool Tree=false, bool Linear=false>
__global__ void wm_cuda_gqa_values(float *out,const float *prob,const float *values,wm_params p,const wm_tree *tree=nullptr) {
    __shared__ float4 parts[8][4][32];
    uint lane=threadIdx.x, warp=threadIdx.y, t=blockIdx.y, h=blockIdx.x*4;
    p.position+=Tree ? tree->depth[t] : t;
    uint count=wm_visible(p), first=p.position+1-count;
    uint channel=(h/p.headsPerKV)*128+lane*4;
    float4 acc[4]={};
    uint i=warp;
    if constexpr (Linear) {
        // Only the verified prefix is contiguous. Load groups of eight
        // rows while the warp can use them without following tree edges.
        uint end=Tree ? p.origin : count;
        for (;i+56<end;i+=64) {
            float4 v[8];
            float weights[4][8];
            #pragma unroll
            for (uint k=0;k<8;k++)
                v[k]=*reinterpret_cast<const float4 *>(values+(i+8*k)*p.stride+channel);
            #pragma unroll
            for (uint j=0;j<4;j++)
                #pragma unroll
                for (uint k=0;k<8;k++) weights[j][k]=prob[t*p.xStep+(h+j)*count+i+8*k];
            #pragma unroll
            for (uint k=0;k<8;k++)
                #pragma unroll
                for (uint j=0;j<4;j++) {
                    float a=weights[j][k];
                    acc[j].x+=a*v[k].x; acc[j].y+=a*v[k].y;
                    acc[j].z+=a*v[k].z; acc[j].w+=a*v[k].w;
                }
        }
    }
    uint slot=wm_slot(first+i,p);
    for (;i<count;i+=8) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        uint base=slot*p.stride+channel;
        float4 v;
        if (Linear || !p.kvBits) v=*reinterpret_cast<const float4 *>(values+base);
        else v=make_float4(wm_kv(values,base,p.kvBits),wm_kv(values,base+1,p.kvBits),
                           wm_kv(values,base+2,p.kvBits),wm_kv(values,base+3,p.kvBits));
        #pragma unroll
        for (uint j=0;j<4;j++) {
            float a=prob[t*p.xStep+(h+j)*count+i];
            acc[j].x+=a*v.x; acc[j].y+=a*v.y;
            acc[j].z+=a*v.z; acc[j].w+=a*v.w;
        }
        slot+=8;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
    #pragma unroll
    for (uint j=0;j<4;j++) parts[warp][j][lane]=acc[j];
    __syncthreads();
    if (warp<4) {
        float4 sum=parts[0][warp][lane];
        #pragma unroll
        for (uint j=1;j<8;j++) {
            float4 v=parts[j][warp][lane];
            sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
        }
        *reinterpret_cast<float4 *>(out+t*p.outStep+(h+warp)*128+lane*4)=sum;
    }
}

// Calibrated FP4 activations are sensitive to small attention errors.
// Keep one sliding row for four query heads on chip. Match the four
// partial dots from wm_cuda_gqa_scores, the warp-ordered softmax sum
// and finally the eight value sums from wm_cuda_gqa_values.
template<bool Tree=false>
__global__ void wm_cuda_window(float *out,const float *q,const float *keys,const float *values,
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

// Long verification rows no longer fit in shared memory. Let all warps
// find the peak and write the result. One warp keeps the original sum
// order. Recomputing exp is cheaper than writing and rereading a full
// row of intermediate probabilities on the Spark.
__global__ void __launch_bounds__(1024) wm_cuda_long_softmax(
        float *out,const float *x,wm_params p,const wm_tree *tree) {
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
__global__ void wm_cuda_softmax(float *out,const float *x,wm_params p,
                                const float *blocks=nullptr,uint pitch=0) {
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
