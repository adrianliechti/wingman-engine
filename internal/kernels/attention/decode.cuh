// Split a long history among eight warps. Adjacent lanes load adjacent
// channels of the same value row, including when the window wraps.
template<uint Layout=0>
__global__ void wm_attention_mix_decode(float *out,const float *prob,const float *values,wm_params p,
                                       const float *list=nullptr) {
    wm_decode_params(p);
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
__global__ void wm_attention_score_gqa(float *out,const float *q,const float *keys,wm_params p,const wm_tree *tree=nullptr) {
    wm_decode_params(p);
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

// Keep the eight ordered partial sums used by wm_attention_mix_decode.
// Four heads share each value vector and each reads its own probabilities.
template<bool Tree=false, bool Linear=false>
__global__ void wm_attention_mix_decode_gqa(float *out,const float *prob,const float *values,wm_params p,const wm_tree *tree=nullptr) {
    wm_decode_params(p);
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
