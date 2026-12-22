// One warp per selected key and KV head. Share the key across the
// eight query heads, keeping wm_attention_score's dot product and lane order.
template<uint Bits>
__global__ void wm_attention_score_blocks(float *out,const float *q,const float *keys,
                                     const float *blocks,wm_params p) {
    wm_decode_params(p);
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
__global__ void wm_attention_score_selected(float *out,const float *q,const float *keys,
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
__global__ void wm_attention_mix_selected(float *out,const float *prob,const float *values,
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
