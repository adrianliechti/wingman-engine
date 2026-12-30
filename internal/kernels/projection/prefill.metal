// Four SIMD groups split a prompt tile into quadrants. Expand a packed
// word once and use it for every prompt row in that threadgroup.
#if defined(WM_MATRIX)
// MPSMatrixMultiplication accepts FP16 weights and FP32 activations. Expand
// each weight once per projection instead of once per tile of image rows.
kernel void wm_projection_unpack(device half4 *out [[buffer(0)]], device const uint *w [[buffer(1)]],
                           constant wm_params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i>=p.elements/4) return;
    float4 v;
    if (p.format==1) {
        v=wm_bfloat4(reinterpret_cast<device const uint2 *>(w)[i]);
    } else if (p.format==4) {
        wm_affine a=wm_affine4(w,i/2,p);
        v=wm_unpack4(w[i/2]>>(16*(i%2)),a.scale,a.bias);
    } else {
        uint g=p.elements/4+i/16;
        v=wm_unpack8(w[i],wm_float(w[g]),wm_float(w[g+p.elements/64]));
    }
    out[i]=half4(v);
}

template<typename T>
inline void wm_projection_word(threadgroup vec<T,4> *dst, device const uint *w,
                               uint base, constant wm_params &p) {
    if (p.format==4 || p.format==WM_FRACTIONAL) {
        uint word=w[base/8];
        wm_affine a=wm_affine4(w,base/8,p);
        dst[0]=vec<T,4>(wm_unpack4(word,a.scale,a.bias));
        dst[1]=vec<T,4>(wm_unpack4(word>>16,a.scale,a.bias));
    } else if (p.format==8) {
        uint group=p.elements/4+base/64;
        float scale=wm_float(w[group]), bias=wm_float(w[group+p.elements/64]);
        uint2 codes=reinterpret_cast<device const uint2 *>(w)[base/8];
        dst[0]=vec<T,4>(wm_unpack8(codes.x,scale,bias));
        dst[1]=vec<T,4>(wm_unpack8(codes.y,scale,bias));
    } else if (p.format==WM_NVFP4) {
        uint word=w[base/8];
        float scale=wm_nv_scale(w,base,p.elements);
        dst[0]=vec<T,4>(wm_e2m1x4(word,scale));
        dst[1]=vec<T,4>(wm_e2m1x4(word>>16,scale));
    } else if (p.format==1) {
        device const uint2 *bf=reinterpret_cast<device const uint2 *>(w+base/2);
        dst[0]=vec<T,4>(wm_bfloat4(bf[0]));
        dst[1]=vec<T,4>(wm_bfloat4(bf[1]));
    } else {
        threadgroup T *v=reinterpret_cast<threadgroup T *>(dst);
        for (uint i=0;i<8;i++) v[i]=T(wm_read(w,base+i,p.format,p.elements));
    }
}

template<uint Tokens, uint Rows, bool Mix=false, typename T=float, typename Matrix=simdgroup_float8x8>
inline void wm_dense_tile(
    device float *out, device const float *x, device const uint *w,
    constant wm_params &p, uint2 tile, ushort tid, ushort sg,
    threadgroup float4 *buf, device const float4 *norm=nullptr) {
    using Vec=vec<T,4>;
    auto mem=reinterpret_cast<threadgroup Vec *>(buf);
    threadgroup Vec *weights=mem+Tokens*8;
    threadgroup T *a=reinterpret_cast<threadgroup T *>(mem);
    threadgroup T *b=reinterpret_cast<threadgroup T *>(weights);
    // A mixer tile projects the same eight channels of all four
    // streams, keeping the gate values local to this threadgroup.
    const uint firstRow=tile.x*(Mix ? 8 : Rows), firstToken=tile.y*Tokens;
    const uint local=tid/4, col=(tid%4)*8;
    const uint tm=(sg/2)*(Tokens/2), tn=(sg%2)*(Rows/2);
    constexpr uint M=Tokens/16, N=Rows/16;
    simdgroup_float8x8 acc[M][N];
    for (uint i=0;i<M;i++) for (uint j=0;j<N;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);

    for (uint k=0;k<p.width;k+=32) {
        for (uint t=0;t<Tokens;t+=32) {
            uint token=min(firstToken+t+local,p.batch-1);
            device const float4 *v=reinterpret_cast<device const float4 *>(x+token*p.xStep+k+col);
            mem[t*8+2*tid]=Vec(v[0]);
            mem[t*8+2*tid+1]=Vec(v[1]);
        }
        for (uint r=0;r<Rows;r+=32) {
            uint row=Mix ? (local/8)*2048+local%8 : r+local;
            uint base=(firstRow+row)*p.width+k+col;
            wm_projection_word(weights+r*8+2*tid,w,base,p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s=0;s<32;s+=8) {
            Matrix u[M],v[N];
            for (uint i=0;i<M;i++) simdgroup_load(u[i],a+(tm+8*i)*32+s,32,0,false);
            for (uint j=0;j<N;j++) simdgroup_load(v[j],b+(tn+8*j)*32+s,32,0,true);
            for (uint i=0;i<M;i++) for (uint j=0;j<N;j++)
                simdgroup_multiply_accumulate(acc[i][j],u[i],v[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A complete tile has a contiguous destination for each token.
    if (!Mix && !p.stride && firstToken+Tokens<=p.batch) {
        for (uint i=0;i<M;i++) for (uint j=0;j<N;j++)
            simdgroup_store(acc[i][j],out+(firstToken+tm+8*i)*p.outStep+firstRow+tn+8*j,p.outStep,0,false);
        return;
    }
    // Reuse staging memory for the scatter, including V projections
    // whose destination can wrap around the end of the KV ring.
    threadgroup float *scratch=reinterpret_cast<threadgroup float *>(buf);
    for (uint i=0;i<M;i++) for (uint j=0;j<N;j++)
        simdgroup_store(acc[i][j],scratch+(tm+8*i)*Rows+tn+8*j,Rows,0,false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (Mix) {
        uint t=firstToken+tid/2, c=firstRow/4+tid%2;
        if (t>=p.batch) return;
        float4 v=0;
        for (uint j=0;j<4;j++) {
            float4 gate=buf[(tid/2)*8+2*j+tid%2];
            v+=norm[t*2048+j*512+c]*(1.f/(1.f+exp(-gate)));
        }
        reinterpret_cast<device float4 *>(out)[t*512+c]=v*0.25f;
        return;
    }
    for (uint t=0;t<Tokens;t+=32) {
        uint token=firstToken+t+local;
        if (token>=p.batch) continue;
        uint row=p.stride ? wm_slot(p.position+token,p)*p.stride : token*p.outStep;
        device float4 *result=reinterpret_cast<device float4 *>(out+row+firstRow+col);
        for (uint j=0;j<Rows;j+=32) {
            uint start=((t+local)*Rows+col+j)/4;
            result[j/4]=buf[start];
            result[j/4+1]=buf[start+1];
        }
    }
}

kernel void wm_projection_dense_mm(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[768];
    wm_dense_tile<64,32>(out,x,w,p,tile,tid,sg,mem);
}

kernel void wm_projection_streams(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float4 *norm [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[768];
    wm_dense_tile<64,32,true>(out,x,w,p,tile,tid,sg,mem,norm);
}

// Smaller tiles double the available workgroups for Qwen's narrow
// BF16 projections and use 8 KiB of staging memory per group.
kernel void wm_projection_dense_small(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[512];
    wm_dense_tile<32,32>(out,x,w,p,tile,tid,sg,mem);
}

// A final partial tile reuses the last input row. Store full matrices
// where possible and write only the valid lanes of the last eight rows.
template<typename T, typename Matrix>
inline void wm_muse_store(device T *out, constant wm_params &p, uint row, uint col,
                          ushort lane, thread Matrix &value) {
    if (row+8<=p.batch) {
        simdgroup_store(value,out+row*p.outStep+col,p.outStep,0,false);
    } else {
        row+=((lane>>2)&4u)+((lane>>1)&3u);
        col+=((lane>>1)&4u)+2*(lane&1u);
        if (row<p.batch) {
            out[row*p.outStep+col]=value.thread_elements()[0];
            out[row*p.outStep+col+1]=value.thread_elements()[1];
        }
    }
}

// A full Muse tile advances 64 columns per pair of barriers.
// In the 128-token tile eight SIMD groups reuse the same 64 weight rows.
template<uint Tokens, typename T, uint Format, bool Gate=false>
inline void wm_muse_tile(
    device float *out, device const vec<T,4> *x, device const uint *w,
    constant wm_params &p, uint2 tile, ushort tid, ushort sg,
    threadgroup half4 *mem, device const uint *up=nullptr) {
    constexpr uint Step=Tokens/4, Rows=64/Step;
    uint t=tile.y*Tokens, r=tile.x*(Gate ? 32 : 64), row=tid/8, col=(tid%8)*8;
    uint tm=(sg/2)*32, tn=(sg%2)*(Gate ? 16 : 32);
    threadgroup half *a=reinterpret_cast<threadgroup half *>(mem);
    threadgroup half *b=a+Tokens*64;
    simdgroup_float8x8 acc[4][4];
    for (uint i=0;i<4;i++) for (uint j=0;j<4;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0;k<p.width;k+=64) {
        half4 inputs[8], weights[2*Rows];
        for (uint i=0;i<Rows;i++) {
            // A paired tile holds 32 gate rows and the corresponding
            // 32 up rows. The two weights share one input tile.
            device const uint *matrix=Gate && i ? up : w;
            uint at=((r+row+(Gate ? 0 : Step*i))*p.width+k+col)/8;
            uint word=matrix[at];
            if (Format==WM_NVFP4) {
                float scale=wm_nv_scale(matrix,8*at,p.elements);
                weights[2*i]=half4(wm_e2m1x4(word,scale));
                weights[2*i+1]=half4(wm_e2m1x4(word>>16,scale));
            } else {
                half2 meta=as_type<half2>(matrix[p.elements/8+at/32]);
                float scale=meta.x, bias=float(meta.y)*scale;
                weights[2*i]=half4(wm_unpack4(word,scale,bias));
                weights[2*i+1]=half4(wm_unpack4(word>>16,scale,bias));
            }
        }
        for (uint i=0;i<4;i++) {
            uint token=min(t+row+Step*i,p.batch-1);
            uint at=(token*p.xStep+k+col)/4;
            inputs[2*i]=half4(x[at]);
            inputs[2*i+1]=half4(x[at+1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=0;i<4;i++) {
            uint at=2*tid+i*Step*16;
            mem[at]=inputs[2*i];
            mem[at+1]=inputs[2*i+1];
        }
        for (uint i=0;i<Rows;i++) {
            uint at=Tokens*16+2*tid+i*Step*16;
            mem[at]=weights[2*i];
            mem[at+1]=weights[2*i+1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s=0;s<64;s+=8) {
            simdgroup_half8x8 u[4],v[4];
            for (uint i=0;i<4;i++) simdgroup_load(u[i],a+(tm+8*i)*64+s,64,0,false);
            for (uint j=0;j<4;j++) {
                uint at=tn+8*j+(Gate && j>=2 ? 16 : 0);
                simdgroup_load(v[j],b+at*64+s,64,0,true);
            }
            for (uint i=0;i<4;i++) for (uint j=0;j<4;j++)
                simdgroup_multiply_accumulate(acc[i][j],u[i],v[j],acc[i][j]);
        }
    }
    if (Gate) {
        // The only consumer is another FP16 tile. Round after the
        // full FP32 gate expression, exactly where wm_projection_half_input would.
        device half *hidden=reinterpret_cast<device half *>(out);
        for (uint i=0;i<4;i++) for (uint j=0;j<2;j++) {
            simdgroup_half8x8 y;
            for (uint k=0;k<2;k++) {
                float a=acc[i][j].thread_elements()[k], b=acc[i][j+2].thread_elements()[k];
                y.thread_elements()[k]=half(wm_gate_value(a,b));
            }
            wm_muse_store(hidden,p,t+tm+8*i,r+tn+8*j,tid%32,y);
        }
    } else for (uint i=0;i<4;i++) for (uint j=0;j<4;j++)
        wm_muse_store(out,p,t+tm+8*i,r+tn+8*j,tid%32,acc[i][j]);
}

// Round each input once before it is shared by many output tiles.
kernel void wm_projection_half_input(device half4 *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i]=half4(x[i]);
}

kernel void wm_projection_dense_fractional(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_FRACTIONAL>(out,x,w,p,tile,tid,sg,mem);
}

kernel void wm_projection_dense_nvfp4(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_NVFP4>(out,x,w,p,tile,tid,sg,mem);
}

// Muse prompt projections use half operands with FP32 accumulation.
// The staging area also holds a complete 64 by 64 FP32 output tile.
kernel void wm_projection_dense_half(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[1024];
    if (!p.stride && p.width%64==0 && (p.format==WM_FRACTIONAL || p.format==WM_NVFP4)) {
        auto input=reinterpret_cast<device const float4 *>(x);
        auto scratch=reinterpret_cast<threadgroup half4 *>(mem);
        if (p.format==WM_NVFP4) wm_muse_tile<64,float,WM_NVFP4>(out,input,w,p,tile,tid,sg,scratch);
        else wm_muse_tile<64,float,WM_FRACTIONAL>(out,input,w,p,tile,tid,sg,scratch);
        return;
    }
    wm_dense_tile<64,64,false,half,simdgroup_half8x8>(out,x,w,p,tile,tid,sg,mem);
}
#endif
