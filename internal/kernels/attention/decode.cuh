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
// stages in registers. FP32 rows can use 16 lanes per dot to
// halve the query registers and overlap more independent key reads.
template<bool Tree=false, bool FP32=false, uint Rows=32, bool ByKey=false>
__global__ void wm_attention_score_gqa(float *out,const float *q,const float *keys,wm_params p,const wm_tree *tree=nullptr) {
    wm_decode_params(p);
    constexpr uint Lanes=FP32 ? 16 : 8, Columns=128/Lanes, Parts=32/Lanes;
    constexpr int Unroll=FP32 ? 4 : 1;
    const uint t=ByKey ? blockIdx.x : blockIdx.z, tile=ByKey ? blockIdx.z : blockIdx.x;
    const uint h=blockIdx.y*4, lane=threadIdx.x%Lanes;
    const uint mask=((1u<<Lanes)-1)<<(threadIdx.x/Lanes*Lanes);
    p.position+=Tree ? tree->depth[t] : (p.bidirectional ? p.batch-1 : t);
    const uint count=wm_visible(p), first=p.position+1-count;
    uint i=tile*(Rows*Columns)+threadIdx.y*Parts+threadIdx.x/Lanes;
    if (i>=count) return;
    float query[4][Columns];
    #pragma unroll
    for (uint j=0;j<4;j++)
        #pragma unroll
        for (uint c=0;c<Columns;c++) query[j][c]=q[t*p.xStep+(h+j)*128+c*Lanes+lane];
    uint slot=wm_slot(first+i,p), kv=(h/p.headsPerKV)*128;
    #pragma unroll Unroll
    for (uint k=0;k<Rows && i<count;k++,i+=Columns) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        float v[Columns];
        #pragma unroll
        for (uint c=0;c<Columns;c++) v[c]=wm_kv(keys,slot*p.stride+kv+c*Lanes+lane,FP32 ? 0 : p.kvBits);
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

// Nearby blocks consume the same key tile before it leaves L2. For
// short histories, let one token occupy more blocks with a 64-key tile.
// A verification batch has enough work to use the full 256-key tile.
template<bool Tree>
static void wm_launch_gqa_score(cudaStream_t stream,float *out,const float *q,const float *k,
                                wm_params p,const wm_tree *tree) {
    uint keys=p.position+p.batch;
    if (p.window && keys>p.window) keys=p.window;
    dim3 threads(32,4);
    if (!p.kvBits && p.batch==1 && keys<=32768) {
        dim3 blocks(1,p.groups/4,(keys+63)/64);
        wm_attention_score_gqa<Tree,true,8,true><<<blocks,threads,0,stream>>>(out,q,k,p,tree);
    } else if (!p.kvBits && !p.window && !p.slots && keys>2048) {
        uint tiles=(keys+255)/256;
        if (keys>=32768 && tiles<=65535) {
            dim3 blocks(p.batch,p.groups/4,tiles);
            wm_attention_score_gqa<Tree,true,32,true><<<blocks,threads,0,stream>>>(out,q,k,p,tree);
        } else {
            dim3 blocks(tiles,p.groups/4,p.batch);
            wm_attention_score_gqa<Tree,true><<<blocks,threads,0,stream>>>(out,q,k,p,tree);
        }
    } else {
        dim3 blocks((keys+511)/512,p.groups/4,p.batch);
        wm_attention_score_gqa<Tree><<<blocks,threads,0,stream>>>(out,q,k,p,tree);
    }
}

// Split a 128-channel head between two blocks. One-token decode has
// few blocks, so give each head its own pair. During verification two
// heads share each value read. Keep the eight ordered sums per channel.
template<bool Tree=false, uint Heads=2>
__global__ void wm_attention_mix_decode_gqa(float *out,const float *prob,const float *values,wm_params p,const wm_tree *tree=nullptr) {
    wm_decode_params(p);
    constexpr int Rows=Heads==1 ? 8 : 4;
    __shared__ float2 parts[8][Heads][32];
    uint lane=threadIdx.x, warp=threadIdx.y, t=blockIdx.z, h=blockIdx.x*Heads;
    p.position+=Tree ? tree->depth[t] : t;
    uint count=wm_visible(p), first=p.position+1-count;
    uint c=blockIdx.y*64+lane*2, channel=(h/p.headsPerKV)*128+c;
    prob+=t*p.xStep+h*count;
    float2 acc[Heads]={};
    uint i=warp, slot=wm_slot(first+i,p);
    if (!p.kvBits) {
        // Only the prefix before a tree is contiguous. Handle the
        // ancestors separately so a sibling is never included.
        uint end=Tree ? p.origin-min(first,p.origin) : count;
        for (;i+8*(Rows-1)<end;i+=8*Rows) {
            float2 v[Rows];
            float weights[Heads][Rows];
            #pragma unroll
            for (int k=0;k<Rows;k++) {
                uint s=slot+8*k;
                if (p.slots && s>=p.slots) s-=p.slots;
                v[k]=*reinterpret_cast<const float2 *>(values+s*p.stride+channel);
            }
            #pragma unroll
            for (uint j=0;j<Heads;j++)
                #pragma unroll
                for (int k=0;k<Rows;k++) weights[j][k]=prob[j*count+i+8*k];
            #pragma unroll
            for (int k=0;k<Rows;k++)
                #pragma unroll
                for (uint j=0;j<Heads;j++) {
                    float a=weights[j][k];
                    acc[j].x+=a*v[k].x; acc[j].y+=a*v[k].y;
                }
            slot+=8*Rows;
            if (p.slots && slot>=p.slots) slot-=p.slots;
        }
    }
    for (;i<count;i+=8) {
        if (Tree && first+i>=p.origin) slot=wm_slot(p.origin+tree->path[t][first+i-p.origin],p);
        uint base=slot*p.stride+channel;
        float2 v;
        if (!p.kvBits) v=*reinterpret_cast<const float2 *>(values+base);
        else v=make_float2(wm_kv(values,base,p.kvBits),wm_kv(values,base+1,p.kvBits));
        #pragma unroll
        for (uint j=0;j<Heads;j++) {
            float a=prob[j*count+i];
            acc[j].x+=a*v.x; acc[j].y+=a*v.y;
        }
        slot+=8;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
    #pragma unroll
    for (uint j=0;j<Heads;j++) parts[warp][j][lane]=acc[j];
    __syncthreads();
    if (warp<Heads) {
        float2 sum=parts[0][warp][lane];
        #pragma unroll
        for (uint j=1;j<8;j++) {
            float2 v=parts[j][warp][lane];
            sum.x+=v.x; sum.y+=v.y;
        }
        *reinterpret_cast<float2 *>(out+t*p.outStep+(h+warp)*128+c)=sum;
    }
}

// All queries in a DFlash block attend to the same window. Four
// query heads share a value. Transpose the 32 partial sums so the
// original lane order and butterfly reduction stay intact.
__global__ void wm_attention_mix_dflash(float *out,const float *prob,const float *values,wm_params p) {
    __shared__ float parts[32][4][33];
    uint lane=threadIdx.x, warp=threadIdx.y, h=blockIdx.x*4, t=blockIdx.z;
    p.position+=p.batch-1;
    uint count=wm_visible(p), first=p.position+1-count;
    uint kv=blockIdx.x*128+blockIdx.y*32+lane;
    uint slot=wm_slot(first+warp,p);
    float acc[4]={};
    #pragma unroll 4
    for (uint i=warp;i<count;i+=32) {
        float v=values[slot*p.stride+kv];
        #pragma unroll
        for (uint j=0;j<4;j++) acc[j]+=prob[t*p.xStep+(h+j)*count+i]*v;
        slot+=32;
        if (p.slots && slot>=p.slots) slot-=p.slots;
    }
    #pragma unroll
    for (uint j=0;j<4;j++) parts[warp][j][lane]=acc[j];
    __syncthreads();
    #pragma unroll
    for (uint j=0;j<4;j++) {
        float v=wm_sum(parts[lane][j][warp]);
        if (!lane) out[t*p.outStep+(h+j)*128+blockIdx.y*32+warp]=v;
    }
}
