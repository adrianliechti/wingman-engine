#if defined(WM_MATRIX)
// A score tile covers 32 queries and 32 consecutive keys from one head.
// Sliding layers advance the start of the tile with the earliest query.
// Scores are packed with the exact number of visible keys in each row.
kernel void wm_attention_score_mm(
    device float *out [[buffer(0)]], device const float4 *q [[buffer(1)]],
    device const float4 *keys [[buffer(2)]], device const float *mask [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint t0=tile.z*32, h=tile.y;
    uint begin=p.position+t0+1, end=p.position+min(t0+32,p.batch);
    uint k0=tile.x*32+(p.window && begin>p.window ? begin-p.window : 0);
    if (k0>=end) return;
    uint local=tid/4, col=(tid%4)*8;
    uint tm=(sg/2)*16, tn=(sg%2)*16;
    uint qi=min(t0+local,p.batch-1)*p.xStep+h*p.width+col;
    uint ki=wm_slot(min(k0+local,end-1),p)*p.stride+(h/p.headsPerKV)*p.width+col;
    threadgroup float4 mem[512];
    threadgroup float *a=reinterpret_cast<threadgroup float *>(mem);
    threadgroup float *b=a+1024;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k=0;k<p.width;k+=32) {
        for (uint r=0;r<2;r++) {
            mem[2*tid+r]=q[(qi+k)/4+r];
            mem[256+2*tid+r]=keys[(ki+k)/4+r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s=0;s<32;s+=8) {
            simdgroup_float8x8 u[2],v[2];
            for (uint i=0;i<2;i++) {
                simdgroup_load(u[i],a+(tm+8*i)*32+s,32,0,false);
                simdgroup_load(v[i],b+(tn+8*i)*32+s,32,0,true);
            }
            for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
                simdgroup_multiply_accumulate(acc[i][j],u[i],v[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        simdgroup_store(acc[i][j],a+(tm+8*i)*32+tn+8*j,32,0,false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t=t0+local, limit=p.position+t+1;
    if (t>=p.batch) return;
    uint count=p.window ? min(limit,p.window) : limit;
    uint first=limit-count;
    float scale=rsqrt(float(p.width));
    for (uint j=0;j<8;j++) {
        uint k=k0+col+j;
        if (k>=first && k<limit) {
            bool skip=p.indexed && !mask[t*p.wStep+k/4];
            out[t*p.outStep+h*count+k-first]=skip ? -3.4028234e38f : a[8*tid+j]*scale;
        }
    }
}

// Each packed group has one scale followed by 32 codes. Load four
// query fragments together so each lane reuses the scale across all
// four products. Even channel pairs never straddle a packed word.
template<uint Bits>
inline void wm_packed_scores(device const float *q, device const float *keys,
                             thread const uint *offset, uint c, thread simdgroup_float8x8 *acc) {
    constexpr uint mask=(1u<<Bits)-1;
    for (uint k=0;k<256;k+=32) {
        simdgroup_float8x8 a[4];
        for (uint i=0;i<4;i++) simdgroup_load(a[i],q+k+i*8,256,0,true);
        for (uint j=0;j<4;j++) {
            uint base=((offset[j]+k)/32)*(Bits+1);
            float scale=keys[base];
            for (uint i=0;i<4;i++) {
                uint bit=(8*i+c)*Bits;
                uint word=as_type<uint>(keys[base+1+bit/32])>>(bit%32);
                float2 v=(float2(uint2(word,word>>Bits)&mask)-float(mask/2))*scale;
                simdgroup_float8x8 b;
                b.thread_elements()[0]=v.x;
                b.thread_elements()[1]=v.y;
                simdgroup_multiply_accumulate(acc[j],b,a[i],acc[j]);
            }
        }
    }
}

// Multiply 32 selected keys by eight transposed query heads.
kernel void wm_attention_score_blocks(
    device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
    device const float *keys [[buffer(2)]], device const float *list [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_threadgroup]]) {
    uint t=tile.z, count=WM_QWEN_BUDGET+(p.position+t+1)%4;
    uint r=((lane>>2)&4u)+((lane>>1)&3u), c=((lane>>1)&4u)+2*(lane&1u);
    uint head=tile.y*8, first=tile.x*32+r;
    q+=t*p.xStep+head*256;
    list+=t*p.wStep;
    uint channel=tile.y*256+c;
    uint offset[4];
    simdgroup_float8x8 acc[4];
    for (uint j=0;j<4;j++) {
        uint k=first+j*8;
        offset[j]=k<count ? (uint(list[k/4])+k%4)*p.stride+channel : 0;
        acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    if (p.kvBits==8) wm_packed_scores<8>(q,keys,offset,c,acc);
    else if (p.kvBits==4) wm_packed_scores<4>(q,keys,offset,c,acc);
    else for (uint k=0;k<256;k+=8) {
        simdgroup_float8x8 a;
        simdgroup_load(a,q+k,256,0,true);
        #pragma unroll
        for (uint j=0;j<4;j++) {
            simdgroup_float8x8 b;
            uint at=offset[j]+k;
            b.thread_elements()[0]=keys[at];
            b.thread_elements()[1]=keys[at+1];
            simdgroup_multiply_accumulate(acc[j],b,a,acc[j]);
        }
    }
    out+=t*p.outStep+head*count;
    for (uint j=0;j<4;j++) for (uint i=0;i<2;i++) {
        uint k=first+8*j;
        if (k<count) out[(c+i)*count+k]=acc[j].thread_elements()[i]*(1.f/16);
    }
}

// Keep the dense kernel's original lane assignment for the sum. Skipped
// keys would contribute exactly zero after exponentiation.
kernel void wm_attention_softmax_blocks(
    device float *out [[buffer(0)]], device const uint *ranks [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_threadgroup]]) {
    uint end=p.position+tile.y+1, count=WM_QWEN_BUDGET+end%4;
    out+=tile.y*p.outStep+tile.x*count;
    ranks+=tile.y*p.wStep;
    float peak=-3.4028234e38f;
    for (uint i=lane;i<count;i+=32) peak=max(peak,out[i]);
    peak=simd_max(peak);
    for (uint i=lane;i<count;i+=32) out[i]=exp(out[i]-peak);
    simdgroup_barrier(mem_flags::mem_device);
    float sum=0;
    for (uint i=lane;i<end;i+=32) {
        uint rank=ranks[i/4]&WM_RANK_MASK;
        if (!rank) break;
        uint k=(rank-1)*4+i%4;
        if (k<count) sum+=out[k];
    }
    sum=simd_sum(sum);
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i=lane;i<count;i+=32) out[i]/=sum;
}

#endif
