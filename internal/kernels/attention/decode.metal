// Each SIMD group streams one contiguous 128-element window of V. All
// lanes share the same attention probability and write distinct channels.
kernel void wm_attention_mix_values(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+t+1;
    uint count=p.window ? min(end,p.window) : end;
    uint channel=group.x*128+4*lane, h=channel/p.width;
    uint kv=(h/p.headsPerKV)*p.width+channel%p.width;
    device const float4 *v=reinterpret_cast<device const float4 *>(values+kv);
    device const float *a=probs+t*p.xStep+h*count;
    float4 result=0.0f;
    for (uint i=0;i<count;i++) {
        uint offset=wm_slot(end-count+i,p)*p.stride;
        if (!p.kvBits) result+=a[i]*v[offset/4];
        else {
            float4 unpacked;
            for(uint j=0;j<4;j++) unpacked[j]=wm_kv(values,offset+kv+j,p.kvBits);
            result+=a[i]*unpacked;
        }
    }
    *reinterpret_cast<device float4 *>(out+t*p.outStep+channel)=result;
}

// Muse shares a key across 16 heads. DFlash and Voxtral Realtime share
// it across four. Keep the FP32 lane reduction of wm_attention_score.
template<uint Heads>
inline void wm_muse_scores(device float *out, device const float *q, device const float *keys,
                           constant wm_params &p, constant wm_tree &tree, uint2 group, ushort lane) {
    uint t=group.y, end=p.position+(p.bidirectional ? p.batch : (tree.count ? tree.depth[t] : t)+1);
    uint count=p.window ? min(end,p.window) : end;
    uint tiles=(count+7)/8, h=(group.x/tiles)*Heads, k0=(group.x%tiles)*8;
    if (h>=p.groups) return;
    uint kv=(h/p.headsPerKV)*128;
    q+=t*p.xStep+h*128;
    float query[Heads][4];
    for (uint j=0;j<Heads;j++) for (uint i=0;i<4;i++) query[j][i]=q[j*128+lane+i*32];
    for (uint k=k0;k<min(k0+8,count);k++) {
        uint pos=end-count+k;
        if (tree.count && pos>=p.origin) pos=p.origin+tree.path[t][pos-p.origin];
        uint base=wm_slot(pos,p)*p.stride+kv;
        float acc[Heads]={};
        for (uint i=0;i<4;i++) {
            float key=wm_kv(keys,base+lane+32*i,p.kvBits);
            for (uint j=0;j<Heads;j++) acc[j]+=query[j][i]*key;
        }
        for (uint j=0;j<Heads;j++) {
            float v=simd_sum(acc[j]);
            if (!lane) out[t*p.outStep+(h+j)*count+k]=v/sqrt(128.f);
        }
    }
}

kernel void wm_attention_score_muse(device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
                           device const float *keys [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                           constant wm_tree &tree [[buffer(8)]],
                           uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    if (p.headsPerKV==4) wm_muse_scores<4>(out,q,keys,p,tree,group,lane);
    else wm_muse_scores<8>(out,q,keys,p,tree,group,lane);
}

// With only one query token, give each SIMD group 32 channels of one
// head. Unroll consecutive loads while accumulating in token order.
kernel void wm_attention_mix_muse_single(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                           device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                           uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    uint end=p.position+1, count=p.window ? min(end,p.window) : end;
    uint h=group/4, channel=(group%4)*32+lane, kv=(h/p.headsPerKV)*128+channel;
    scores+=h*count;
    uint slot=wm_slot(end-count,p);
    float sum=0;
    #pragma unroll 32
    for (uint i=0;i<count;i++) {
        sum+=scores[i]*values[slot*p.stride+kv];
        if (++slot==p.slots) slot=0;
    }
    out[h*128+channel]=sum;
}

// Several verification rows supply enough parallel work to reuse each
// pair of values across two heads. Only the tail follows tree edges.
kernel void wm_attention_mix_muse(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                           device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                           constant wm_tree &tree [[buffer(8)]],
                           uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+(p.bidirectional ? p.batch : (tree.count ? tree.depth[t] : t)+1);
    uint count=p.window ? min(end,p.window) : end;
    uint h=(group.x/2)*2, channel=(group.x%2)*64+2*lane;
    uint kv=(h/p.headsPerKV)*128+channel;
    scores+=t*p.xStep+h*count;
    float2 a=0, b=0;
    uint slot=wm_slot(end-count,p);
    uint shared=tree.count ? count-min(count,uint(tree.depth[t])+1) : count;
    #pragma unroll 16
    for (uint k=0;k<shared;k++) {
        float2 v=*reinterpret_cast<device const float2 *>(values+slot*p.stride+kv);
        a+=scores[k]*v;
        b+=scores[count+k]*v;
        if (++slot==p.slots) slot=0;
    }
    for (uint k=shared;k<count;k++) {
        uint pos=p.origin+tree.path[t][end-count+k-p.origin];
        float2 v=*reinterpret_cast<device const float2 *>(values+wm_slot(pos,p)*p.stride+kv);
        a+=scores[k]*v;
        b+=scores[count+k]*v;
    }
    out+=t*p.outStep+h*128+channel;
    *reinterpret_cast<device float2 *>(out)=a;
    *reinterpret_cast<device float2 *>(out+128)=b;
}

// A single KV vector feeds eight query heads. Mistral gathers individual
// positions for two such groups per KV head, Qwen consumes four-token
// blocks or dense rows. Preserve the original per-lane reduction order.
template<bool Individual>
inline void wm_gqa_scores(device float *out, device const float *q, device const float *keys,
        device const float *list, constant wm_params &p, uint2 group, ushort lane) {
    uint t=group.y, end=p.position+t+1;
    bool compact=!Individual && p.indexed==WM_COMPACT_BLOCKS;
    uint count=Individual ? min(end,p.window) : (compact ? WM_QWEN_BUDGET+end%4 : end);
    uint h=8*(group.x/count), k=group.x%count;
    if (h>=p.groups) return;
    uint key=k;
    if (Individual) {
        if (end>count) key=uint(list[t*p.wStep+k]);
    } else if (compact) {
        key=uint(list[t*p.wStep+k/4])+k%4;
    } else if (p.indexed==WM_BLOCK_MASK && !list[t*p.wStep+k/4]) {
        if (!lane) for (uint j=0;j<8;j++) out[t*p.outStep+(h+j)*count+k]=-3.4028234e38f;
        return;
    }
    q+=t*p.xStep+h*256;
    uint offset=key*p.stride+(h/(Individual ? 16 : 8))*256;
    float scores[8]={};
    for (uint i=lane;i<256;i+=32) {
        float v=wm_kv(keys,offset+i,p.kvBits);
        #pragma unroll
        for (uint j=0;j<8;j++) scores[j]+=q[j*256+i]*v;
    }
    for (uint j=0;j<8;j++) {
        float v=simd_sum(scores[j]);
        if (!lane) out[t*p.outStep+(h+j)*count+k]=v*(1.f/16);
    }
}

template<bool Individual>
inline void wm_gqa_values(device float *out,device const float *prob,device const float *values,
        device const float *list,constant wm_params &p,uint2 group,ushort lane) {
    uint t=group.y, end=p.position+t+1;
    bool compact=!Individual && p.indexed==WM_COMPACT_BLOCKS;
    uint count=Individual ? min(end,p.window) : (compact ? WM_QWEN_BUDGET+end%4 : end);
    uint h=8*(group.x/64), ch=group.x%64;
    prob+=t*p.xStep+h*count;
    uint offset=(h/(Individual ? 16 : 8))*p.width+4*ch;
    float4 acc[8]={};
    for (uint i=lane;i<(Individual ? count : end);i+=32) {
        uint k=i, pos=i;
        if (Individual) {
            if (end>count) pos=uint(list[t*p.wStep+i]);
        } else if (compact) {
            uint entry=as_type<uint>(list[t*p.wStep+i/4]);
            if (!entry) break;
            k=((entry&WM_RANK_MASK)-1)*4+i%4;
            if (k>=count) break;
            pos=(entry>>WM_RANK_BITS)*32+lane;
        }
        float4 v=wm_kv_vector(values,pos*p.stride+offset,p.kvBits);
        #pragma unroll
        for(uint j=0;j<8;j++) acc[j]+=prob[j*count+k]*v;
    }
    for (uint j=0;j<8;j++) {
        float4 sum=simd_sum(acc[j]);
        if (!lane) *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*256+ch*4)=sum;
    }
}

#define WM_GQA(name, body, individual) \
kernel void name(device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
        device const float *y [[buffer(2)]], device const float *list [[buffer(3)]], \
        constant wm_params &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_threadgroup]]) { \
    body<individual>(out,x,y,list,p,group,lane); \
}
WM_GQA(wm_attention_score_gqa, wm_gqa_scores, false)
WM_GQA(wm_attention_mix_decode_gqa, wm_gqa_values, false)
WM_GQA(wm_attention_score_mistral, wm_gqa_scores, true)
WM_GQA(wm_attention_mix_mistral, wm_gqa_values, true)
#undef WM_GQA
