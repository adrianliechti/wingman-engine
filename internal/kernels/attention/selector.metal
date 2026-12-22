// The softmax and decode kernels share the records from wm_attention_rank_blocks.
// A record packs its original 32-token row and a one-based block rank.
// The 2,048-token budget plus a partial block needs ten bits for rank.
#define WM_RANK_BITS 10u
#define WM_RANK_MASK ((1u << WM_RANK_BITS)-1u)

#if defined(WM_MATRIX)
// Qwen pools four tokens per key. Mistral indexes individual keys and
// weights each query head separately. Both reduce four 128-wide dots.
inline uint wm_candidates(uint end,constant wm_params &p) {
    return p.indexed==WM_SELECTED_KEYS ? end : end/4;
}

// One SIMD group reuses the four query heads across eight keys.
// Preserve the lane assignment and reduction order of wm_attention_index_score.
kernel void wm_attention_index_tile(
    device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
    device const float *keys [[buffer(2)]], device const float *weight [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    uint count=wm_candidates(p.position+tile.y+1,p), first=tile.x*8;
    if (count<=p.stride || first>=count) return;
    q+=tile.y*p.xStep;
    out+=tile.y*p.outStep;
    float values[8][4];
    for (uint i=0;i<8;i++) {
        uint key=min(first+i,count-1);
        for (uint u=0;u<4;u++) values[i][u]=keys[key*128+u*32+lane];
    }
    float scores[8]={};
    for (uint head=0;head<4;head++) {
        float w=p.indexed==WM_SELECTED_KEYS ? weight[tile.y*p.wStep+head] : 1.f;
        float a[4];
        for (uint u=0;u<4;u++) a[u]=q[head*128+u*32+lane];
        for (uint i=0;i<8;i++) {
            float dot=0;
            for (uint u=0;u<4;u++) dot+=a[u]*values[i][u];
            scores[i]+=w*fmax(0.f,simd_sum(dot));
        }
    }
    if (!lane) for (uint i=0;i<8 && first+i<count;i++)
        out[first+i]=p.indexed==WM_SELECTED_KEYS ? scores[i] : scores[i]/sqrt(float(p.width));
}

// Eight queries (four heads each) against sixteen pooled keys. At the
// causal edge shift the last load back into the completed key range.
kernel void wm_attention_index_matrix(
    device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
    device const float *keys [[buffer(2)]], device const float *weight [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint Q=4,K=2;
    uint first=tile.x*K*8,t0=tile.y*Q*2;
    uint last=wm_candidates(p.position+t0+Q*2,p);
    if (last<=p.stride || first>=last) return;
    uint r=((lane>>2)&4u)+((lane>>1)&3u), c=((lane>>1)&4u)+2*(lane&1u);
    simdgroup_float8x8 acc[Q][K];
    for (uint i=0;i<Q;i++) for (uint j=0;j<K;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint d=0;d<128;d+=8) {
        simdgroup_float8x8 a[Q],b[K];
        for (uint i=0;i<Q;i++) simdgroup_load(a[i],q+t0*512+128*i+d,512,0,false);
        for (uint j=0;j<K;j++) {
            uint start=min(first+8*j,last-8);
            simdgroup_load(b[j],keys+start*128+d,128,0,true);
        }
        for(uint i=0;i<Q;i++) for(uint j=0;j<K;j++)
            simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    }

    // Each lane handles one query and pairs of adjacent keys. The four
    // accumulators hold the four heads in the original reduction order.
    uint t=t0+r, count=wm_candidates(p.position+t+1,p);
    if (count<=p.stride) return;
    for (uint j=0;j<K;j++) {
        #pragma clang fp contract(off) reassociate(off)
        float2 v[4];
        for (uint i=0;i<4;i++) {
            auto a=acc[i][j];
            v[i]=max(float2(a.thread_elements()[0],a.thread_elements()[1]),float2(0.f));
            if (p.indexed==WM_SELECTED_KEYS) v[i]*=weight[t*p.wStep+i];
        }
        float2 score=(v[0]+v[1])+(v[2]+v[3]);
        uint base=first+8*j, key=min(base,last-8)+c;
        for (uint m=0;m<2;m++) if (key+m>=base && key+m<count)
            out[t*p.outStep+key+m]=p.indexed==WM_SELECTED_KEYS ? score[m] : score[m]/sqrt(float(p.width));
    }
}

// A sortable unsigned key for positive and negative scores. Both signed
// zeros participate in the same tie. wm_m_cutoff reverses the mapping.
inline uint wm_index_ordinal(float value) {
    uint bits=value==0.f ? 0u : as_type<uint>(value);
    return bits^(bits>>31 ? 0xffffffffu : 0x80000000u);
}

// Find the cutoff one byte at a time,
// keeping the number of places still open within the winning bucket.
// Each SIMD group has its own histogram to reduce atomic contention.
inline uint wm_radix_cutoff(device const float *x, uint count, uint need, int stop,
        threadgroup atomic_uint *bins,threadgroup uint *sizes,threadgroup uint *state,
        ushort tid,ushort sg,ushort lane) {
    uint prefix=0;
    for (int shift=24;shift>=stop;shift-=8) {
        for (uint j=0;j<8;j++) atomic_store_explicit(bins+256*j+tid,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<count;i+=256) {
            uint bits=(wm_index_ordinal(x[i])^prefix)>>uint(shift);
            if (bits<256) atomic_fetch_add_explicit(bins+256*sg+bits,1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint hits=0, bucket=255-tid;
        for (uint j=0;j<8;j++) hits+=atomic_load_explicit(bins+256*j+bucket,memory_order_relaxed);
        // Visit buckets in descending order. Add the totals of earlier
        // SIMD groups to get the number of scores above this bucket.
        uint offset=simd_prefix_exclusive_sum(hits);
        if (lane==31) sizes[sg]=offset+hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        offset+=simd_sum(lane<sg ? sizes[lane%8] : 0u);
        if (offset<need && offset+hits>=need) {
            state[0]=prefix|(bucket<<uint(shift));
            state[1]=need-offset;
            state[2]=hits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix=state[0];
        need=state[1];
    }
    return prefix;
}

// Mistral consumes absolute positions in causal order. Prefix counts
// give each winner its destination, including ties across SIMD groups.
inline void wm_selected_keys(device float *out,device const float *x,uint count,float cutoff,uint ties,
        threadgroup uint2 *partial,ushort tid,ushort sg,ushort lane) {
    uint2 totals=0;
    for (uint start=0;start<count;start+=256) {
        uint i=start+tid;
        float v=i<count ? x[i] : 0.f;
        uint2 hit=uint2(i<count && v>cutoff,i<count && v==cutoff);
        uint2 rank=simd_prefix_exclusive_sum(hit);
        if (lane==31) partial[sg]=rank+hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 n=lane<8 ? partial[lane%8] : uint2(0);
        rank+=totals+simd_sum(lane<sg ? n : uint2(0));
        totals+=simd_sum(n);
        if (hit.x || (hit.y && rank.y<ties)) out[rank.x+min(rank.y,ties)]=float(i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void wm_attention_select_radix(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    constant wm_params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint count=wm_candidates(p.position+tile.y+1,p);
    x+=tile.y*p.xStep;
    out+=tile.y*p.outStep;
    if (count<=p.stride) {
        if (p.indexed!=WM_SELECTED_KEYS) for (uint i=tid;i<=count;i+=256) out[i]=1.f;
        return;
    }
    threadgroup atomic_uint bins[8*256];
    threadgroup uint sizes[8], state[3];
    uint prefix=wm_radix_cutoff(x,count,p.stride,0,bins,sizes,state,tid,sg,lane);
    uint need=state[1];
    float cutoff=wm_m_cutoff(prefix);
    threadgroup uint2 partial[8];
    if (p.indexed==WM_SELECTED_KEYS) {
        wm_selected_keys(out,x,count,cutoff,need,partial,tid,sg,lane);
        return;
    }
    if (state[2]==need) {
        for (uint i=tid;i<count;i+=256) out[i]=float(x[i]>=cutoff);
    } else if (!sg) {
        // A tie straddles the cutoff. Keep the earliest blocks first.
        for (uint base=0;base<count;base+=32) {
            uint i=base+lane;
            bool equal=i<count && x[i]==cutoff;
            uint rank=simd_prefix_exclusive_sum(uint(equal));
            uint ties=simd_sum(uint(equal));
            if (i<count) out[i]=float(x[i]>cutoff || (equal && rank<need));
            need-=min(need,ties);
        }
    }
    if (!tid) out[count]=1.f;
}

// One bound per threadgroup over disjoint stripes of pooled keys.
// The selector reduces these 256 values once per query, off the MMA path.
kernel void wm_attention_index_norms(device float *bounds [[buffer(0)]],device const float *keys [[buffer(1)]],
        constant wm_params &p [[buffer(4)]],uint block [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    uint n=wm_candidates(p.position+p.batch,p);
    float high=0.f;
    for (uint i=block*8+sg;i<n;i+=256*8) {
        float4 v=reinterpret_cast<device const float4 *>(keys)[i*32+lane];
        high=max(high,simd_sum(dot(v,v)));
    }
    if (!lane) partial[sg]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        high=simd_max(partial[lane%8]);
        if (!lane) bounds[block]=high;
    }
}

// Matrix multiplication changes FP32 reduction order. Before selecting
// blocks, find the 16 high bits of the approximate cutoff. Re-score every
// key that could cross that bucket in the original 32-lane order.
kernel void wm_attention_index_refine(device float *scores [[buffer(0)]],device const float *q [[buffer(1)]],
        device const float *keys [[buffer(2)]],device const float *weight [[buffer(3)]],
        device const float *bounds [[buffer(6)]],
        constant wm_params &p [[buffer(4)]],uint t [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    uint count=wm_candidates(p.position+t+1,p);
    if (count<=p.stride) return;
    q+=t*p.xStep;
    scores+=t*p.outStep;
    threadgroup atomic_uint bins[8*256];
    threadgroup uint sizes[8], state[3];
    threadgroup float norms[8];
    float high=simd_max(bounds[tid]);
    if (!lane) norms[sg]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high=simd_max(norms[lane%8]);
    float query[4][4], norm=0.f;
    for (uint h=0;h<4;h++) {
        float s=0.f;
        for (uint i=0;i<4;i++) {
            float v=q[h*128+32*i+lane];
            query[h][i]=v;
            s+=v*v;
        }
        float w=p.indexed==WM_SELECTED_KEYS ? fabs(weight[t*p.wStep+h]) : 1.f/sqrt(128.f);
        norm+=w*sqrt(simd_sum(s));
    }
    // Cauchy-Schwarz bounds each dot by the product of norms. Allow both
    // scores moving across the cutoff. 2^-15 exceeds twice the combined
    // FP32 roundoff bounds of a 128-term dot and the reference tree.
    float margin=0x1p-15f*norm*sqrt(high)+1.e-28f;
    uint prefix=wm_radix_cutoff(scores,count,p.stride,16,bins,sizes,state,tid,sg,lane);
    float low=wm_m_cutoff(prefix)-margin, top=wm_m_cutoff(prefix|65535u)+margin;
    for (uint base=sg*32;base<count;base+=256) {
        uint k=base+lane;
        float x=k<count ? scores[k] : -1.f;
        uint candidates=simd_sum(uint(k<count && x>=low && x<=top)<<lane);
        while (candidates) {
            uint key=base+ctz(candidates);
            float score=0.f;
            for (uint h=0;h<4;h++) {
                float v=0.f;
                for (uint i=0;i<4;i++) v+=query[h][i]*keys[key*128+i*32+lane];
                float w=p.indexed==WM_SELECTED_KEYS ? weight[t*p.wStep+h] : 1.f;
                score+=w*max(0.f,simd_sum(v));
            }
            if (!lane) scores[key]=p.indexed==WM_SELECTED_KEYS ? score : score/sqrt(float(p.width));
            candidates&=candidates-1;
        }
    }
}

// Reuse the score buffer for a chronological list of absolute offsets.
// In the old mask, keep a separate list for each group of four lanes.
// This lets softmax and decode skip gaps without changing the order of
// additions within a lane. Zero terminates a list that has unused space.
kernel void wm_attention_rank_blocks(
    device float *list [[buffer(0)]], device uint *mask [[buffer(1)]],
    constant wm_params &p [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_threadgroup]]) {
    uint n=(p.position+t+4)/4, total=0;
    mask+=t*p.outStep;
    list+=t*p.xStep;
    uint before=(1u<<lane)-1, column=lane%8, used=0;
    for (uint base=0;base<n;base+=32) {
        uint i=base+lane;
        bool take=i<n && mask[i]!=0;
        uint bits=simd_sum(uint(take)<<lane);
        // Every eighth block maps to the same four lanes.
        uint same=bits&(0x01010101u<<column);
        // Compact in place. Every destination is at or before its source.
        simdgroup_barrier(mem_flags::mem_device);
        if (take) {
            uint rank=total+popcount(bits&before);
            list[rank]=float(i*4);
            uint row=used+popcount(same&before);
            mask[row*8+column]=((i/8)<<WM_RANK_BITS)|(rank+1);
        }
        total+=popcount(bits);
        used+=popcount(same);
    }
    if (lane<8 && used*8+column<n) mask[used*8+column]=0;
}

#endif
