inline float4 wm_expert_activation(float4 v, constant wm_params &p) {
    if (!p.gelu) return v/(1.0f+exp(-v));
    return 0.5f*v*(1.0f+tanh(clamp(0.7978845608f*v*(1.0f+0.044715f*v*v),-20.0f,20.0f)));
}

// A slot is one (token, top-k rank) pair. Each expert sees at most one
// slot per token. Collect these in groups of up to four. Slots are one
// based in the list so zero means inactive. Only the first slot of a
// group computes its weights and scatters the results to all four slots.
kernel void wm_experts_group_slots(
    device const float *choices [[buffer(2)]],
    constant wm_params &p [[buffer(4)]],
    device uint4 *links [[buffer(6)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint slots[64];
    uint count=0, total=p.batch*(p.yStep/2);
    for (uint start=0;start<total;start+=32) {
        uint slot=start+lane;
        uint hit=slot<total && uint(choices[2*slot])==expert;
        uint rank=simd_prefix_exclusive_sum(hit);
        if (hit) slots[count+rank]=slot+1;
        count+=simd_sum(hit);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<count;i+=32) {
        uint4 list=uint4(0);
        if (i%4==0) {
            list.x=slots[i];
            if (i+1<count) list.y=slots[i+1];
            if (i+2<count) list.z=slots[i+2];
            if (i+3<count) list.w=slots[i+3];
        }
        links[slots[i]-1]=list;
    }
}

inline float wm_dot8(device const float4 *x, float4 lo, float4 hi) {
    return dot(x[0],lo)+dot(x[1],hi);
}

inline float4 wm_group_dot(device const uint *w, device const float *x,
                           uint base, uint4 list, constant wm_params &p, uint lane) {
    // Gate and up read the token's activation. Down reads a distinct
    // intermediate row for each routed slot.
    uint4 rows=(list-1u)/(p.headsPerKV ? 1u : p.yStep/2);
    uint4 offsets=rows*(p.width/4);
    device const float4 *input=reinterpret_cast<device const float4 *>(x);
    float4 v=0.0f;
    for (uint i=lane;i<p.width/8;i+=32) {
        uint idx=base/8+i;
        uint word=w[idx];
        wm_affine a4=wm_affine4(w,idx,p);
        float scale=a4.scale, bias=a4.bias;
        float4 lo=wm_unpack4(word,scale,bias);
        float4 hi=wm_unpack4(word>>16,scale,bias);
        device const float4 *a=input+2*i;
        v.x+=wm_dot8(a+offsets.x,lo,hi);
        if (list.y) v.y+=wm_dot8(a+offsets.y,lo,hi);
        if (list.z) v.z+=wm_dot8(a+offsets.z,lo,hi);
        if (list.w) v.w+=wm_dot8(a+offsets.w,lo,hi);
    }
    return float4(simd_sum(v.x),simd_sum(v.y),simd_sum(v.z),simd_sum(v.w));
}

kernel void wm_experts_group_project(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *choices [[buffer(2)]],
    device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    device const uint4 *links [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    uint4 list=links[group.y];
    if (list.x==0) return;
    uint expert=uint(choices[2*group.y]);
    uint offset=(expert*(p.headsPerKV ? 1u : 2u)*p.stride+group.x)*p.width;
    float4 v=wm_group_dot(w,x,offset,list,p,lane);
    if (!p.headsPerKV) {
        float4 up=wm_group_dot(w,x,offset+p.stride*p.width,list,p,lane);
        v=wm_expert_activation(v,p)*up;
    }
    if (lane==0) {
        for (uint i=0;i<4;i++) if (list[i])
            out[(list[i]-1)*p.stride+group.x]=v[i];
    }
}

// Reduce in original rank order, independent of grouping.
kernel void wm_experts_group_reduce(
    device float *out [[buffer(0)]],
    device const float *parts [[buffer(1)]],
    device const float *choices [[buffer(2)]],
    constant wm_params &p [[buffer(4)]],
    uint2 coord [[thread_position_in_grid]]) {
    if (coord.x>=p.stride) return;
    float v=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        uint slot=coord.y*p.headsPerKV+j;
        v+=parts[slot*p.stride+coord.x]*choices[2*slot+1];
    }
    out[coord.y*p.outStep+coord.x]=v;
}

#if defined(WM_MATRIX)
// Tile zero holds the number of live tiles. Compact the routes on device
// so projection grids need no readback. Each slot still owns a distinct
// intermediate and the final sum follows top-k order.
struct wm_route_tile {
    uint expert, count;
    uint slots[32];
};

kernel void wm_experts_compact_routes(
    device const float *choices [[buffer(2)]],
    constant wm_params &p [[buffer(4)]],
    device wm_route_tile *tiles [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[512];
    threadgroup uint offsets[512];
    uint experts=p.elements/(p.width*p.stride*(p.format==WM_MXFP4 ? 1u : 2u));
    uint slots=p.batch*(p.yStep/2);
    for (uint e=tid;e<experts;e+=128)
        atomic_store_explicit(&counts[e],0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s=tid;s<slots;s+=128)
        atomic_fetch_add_explicit(&counts[uint(choices[2*s])],1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        uint total=0;
        for (uint e=tid;e<((experts+31u)&~31u);e+=32) {
            uint n=e<experts ? atomic_load_explicit(&counts[e],memory_order_relaxed) : 0;
            uint blocks=(n+31)/32;
            uint first=1+total+simd_prefix_exclusive_sum(blocks);
            if (n) offsets[e]=first;
            for (uint i=0;i<blocks;i++) {
                tiles[first+i].expert=e;
                tiles[first+i].count=min(32u,n-32*i);
            }
            total+=simd_sum(blocks);
        }
        if (!tid) tiles[0].count=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s=tid;s<slots;s+=128) {
        uint e=uint(choices[2*s]);
        uint index=atomic_fetch_sub_explicit(&counts[e],1u,memory_order_relaxed)-1;
        tiles[offsets[e]+index/32].slots[index%32]=s;
    }
}

inline void wm_stage_expert(threadgroup float4 *dst, device const uint *w,
                            constant wm_params &p, uint i) {
    if (p.format==WM_MXFP4 || p.format==WM_ROUTED_NVFP4) {
        uint word=w[i];
        float scale;
        if (p.format==WM_ROUTED_NVFP4) {
            scale=wm_nv_factor(w,i*8,p.elements)*wm_nv_block(w,i*8,p.elements);
        } else {
            uint e=(w[p.elements/8+i/16]>>(8*((i/4)%4)))&255u;
            scale=e ? wm_float(e<<23) : 0x1p-127f;
        }
        dst[0]=wm_e2m1x4(word,scale);
        dst[1]=wm_e2m1x4(word>>16,scale);
    } else {
        wm_projection_word(dst,w,i*8,p);
    }
}

// The affine kernels can issue their reads while the previous tile is
// still in use. Only the writes to staging memory need to wait.
struct wm_expert_word {
    uint codes;
    wm_affine affine;
};

inline wm_expert_word wm_load_expert(device const uint *w, uint index, constant wm_params &p) {
    return {w[index],wm_affine4(w,index,p)};
}

inline void wm_store_expert(threadgroup float4 *dst, wm_expert_word word) {
    dst[0]=wm_unpack4(word.codes,word.affine.scale,word.affine.bias);
    dst[1]=wm_unpack4(word.codes>>16,word.affine.scale,word.affine.bias);
}

// Each SIMD group owns eight output channels, advancing over 32 features
// at a time. Qwen's gate and up share an activation and are fused before
// the scatter. Mistral applies a clamped squared ReLU to a single product.
template<uint N, bool Pair, bool Affine>
inline void wm_routed_mm(
    device float *out, device const float4 *x, device const uint *w,
    constant wm_params &p, device const wm_route_tile &route,
    uint row, ushort tid, ushort sg, threadgroup float4 *mem) {
    const uint count=route.count;
    const uint local=tid/4, col=tid%4;
    const uint slot=local<count ? route.slots[local] : 0;
    const uint input=p.headsPerKV ? slot : slot/(p.yStep/2);
    const uint wrow=(route.expert*(Pair ? 2u : 1u)*p.stride+row+local);
    const uint k8=p.width/8;
    threadgroup float *a=reinterpret_cast<threadgroup float *>(mem);
    threadgroup float *b=a+1024;
    threadgroup float *c=b+1024;
    simdgroup_float8x8 sums[N/8], ups[N/8];
    for (uint j=0;j<N/8;j++) {
        sums[j]=make_filled_simdgroup_matrix<float,8,8>(0);
        if (Pair) ups[j]=make_filled_simdgroup_matrix<float,8,8>(0);
    }
    for (uint k=0;k<k8;k+=4) {
        uint base=wrow*k8+k+col;
        uint i=2*(input*k8+k+col);
        float4 left=x[i], right=x[i+1];
        wm_expert_word gate,up;
        if (Affine) {
            gate=wm_load_expert(w,base,p);
            if (Pair) up=wm_load_expert(w,base+p.stride*k8,p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (local<N) {
            mem[2*tid]=left;
            mem[2*tid+1]=right;
        }
        if (Affine) {
            wm_store_expert(mem+256+2*tid,gate);
            if (Pair) wm_store_expert(mem+512+2*tid,up);
        } else {
            wm_stage_expert(mem+256+2*tid,w,p,base);
            if (Pair) wm_stage_expert(mem+512+2*tid,w,p,base+p.stride*k8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<32;i+=8) {
            simdgroup_float8x8 g,u;
            simdgroup_load(g,b+sg*256+i,32,0,true);
            if (Pair) simdgroup_load(u,c+sg*256+i,32,0,true);
            for (uint j=0;j<N/8;j++) {
                simdgroup_float8x8 v;
                simdgroup_load(v,a+j*256+i,32,0,false);
                simdgroup_multiply_accumulate(sums[j],v,g,sums[j]);
                if (Pair) simdgroup_multiply_accumulate(ups[j],v,u,ups[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=0;j<N/8;j++) {
        simdgroup_store(sums[j],a+256*j+sg*8,32,0,false);
        if (Pair) simdgroup_store(ups[j],b+256*j+sg*8,32,0,false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local<count) {
        device float4 *dst=reinterpret_cast<device float4 *>(out+slot*p.stride+row);
        for (uint i=0;i<2;i++) {
            float4 v=mem[2*tid+i];
            if (Pair) v=wm_expert_activation(v,p)*mem[256+2*tid+i];
            else if (!p.headsPerKV) {
                v=max(0.0f,16.0f*tanh(v/16.0f));
                v*=v;
            }
            dst[2*col+i]=v;
        }
    }
}

template<bool Pair, bool Affine>
inline void wm_expert_tile(device float *out, device const float4 *x, device const uint *w,
                            constant wm_params &p, device const wm_route_tile *tiles,
                            uint2 group, ushort tid, ushort sg, threadgroup float4 *mem) {
    if (group.y>=tiles[0].count) return;
    device const wm_route_tile &route=tiles[group.y+1];
    uint n=route.count;
    uint row=group.x*32;
    // Compaction assigns slots atomically. A short tail of a busier
    // expert must use the same K order as its full tiles, regardless of
    // which tokens won the last slots. Tiles for each expert are adjacent.
    if ((Affine || p.format==WM_MXFP4 || p.format==WM_ROUTED_NVFP4) && n<=8 &&
        (group.y==0 || tiles[group.y].expert!=route.expert)) {
        wm_fragment_tile<1,true,Pair>(out,x,w,p,row+sg*8,tid%32,n,route.slots,route.expert);
    } else if (n<=16) {
        wm_routed_mm<16,Pair,Affine>(out,x,w,p,route,row,tid,sg,mem);
    } else {
        wm_routed_mm<32,Pair,Affine>(out,x,w,p,route,row,tid,sg,mem);
    }
}

// Gate/up uses one extra 32x32 tile. The down projection and both
// Mistral projections only need two tiles.
#define WM_EXPERT_TILE(name, pair, affine) \
kernel void name(device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]], \
        device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]], \
        device const wm_route_tile *tiles [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], \
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float4 mem[pair ? 768 : 512]; \
    wm_expert_tile<pair,affine>(out,x,w,p,tiles,group,tid,sg,mem); \
}
WM_EXPERT_TILE(wm_experts_gate_tile, true, false)
WM_EXPERT_TILE(wm_experts_project_mm, false, false)
WM_EXPERT_TILE(wm_experts_q4_gate, true, true)
WM_EXPERT_TILE(wm_experts_q4_down, false, true)
#undef WM_EXPERT_TILE
#endif
