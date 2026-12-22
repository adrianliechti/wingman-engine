// Four SIMD groups split a prompt tile into quadrants. Expand a packed
// word once and use it for every prompt row in that threadgroup.
#if defined(WM_MATRIX)
// One SIMD group keeps eight 128-wide queries and their outputs in registers.
// Stream 32 keys at a time through both products, including the short final
// tile of the prompt. Lanes differing by bits 0 and 3 share a matrix row.
kernel void wm_image_tile(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint h=p.stride, pitch=p.slots*128, row=tile.x*8, first=row*pitch+tile.y*128;
    uint head=tile.y/p.headsPerKV, pre=p.bidirectional ? p.window : 0;
    uint pos=p.state-p.elements+row;
    uint start=!p.bidirectional && p.window && pos+1>p.window ? pos+1-p.window : 0;
    uint r=((lane>>2)&4u)+((lane>>1)&3u), c=((lane>>1)&4u)+2*(lane&1u);
    simdgroup_float8x8 q[16], acc[16];
    for (uint i=0;i<16;i++) {
        device const float *src=x+2*pre*h+first+8*i;
        if (row+8<=p.elements) simdgroup_load(q[i],src,pitch,0,false);
        else for (uint a=0;a<2;a++)
            q[i].thread_elements()[a]=row+r<p.elements ? src[r*pitch+c+a] : 0.0f;
        acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    float peak=-3.4028234e38f, sum=0.0f;
    for (uint part=0;part<2;part++) {
        uint count=part ? p.state-pre : pre;
        if (!p.bidirectional) count=min(count,pos+8);
        device const float *keys=(part ? k : x)+head*128;
        device const float *values=(part ? v : x+pre*h)+head*128;
        for (uint t=start;t<count;t+=32) {
            simdgroup_float8x8 scores[4];
            float top=peak;
            for (uint j=0;j<4;j++) {
                uint key=t+8*j;
                scores[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
                for (uint i=0;i<16;i++) {
                    simdgroup_float8x8 b;
                    if (key+8<=count) simdgroup_load(b,keys+key*h+i*8,h,0,true);
                    else for (uint a=0;a<2;a++)
                        b.thread_elements()[a]=key+c+a<count ? keys[(key+c+a)*h+i*8+r] : 0.0f;
                    simdgroup_multiply_accumulate(scores[j],q[i],b,scores[j]);
                }
                for (uint a=0;a<2;a++) {
                    uint col=key+c+a;
                    bool valid=col<count && (p.bidirectional ||
                        (col<=pos+r && (!p.window || col+p.window>pos+r)));
                    float s=valid ? scores[j].thread_elements()[a]*p.queryScale : -3.4028234e38f;
                    scores[j].thread_elements()[a]=s;
                    top=max(top,s);
                }
            }
            top=max(top,simd_shuffle_xor(top,1));
            top=max(top,simd_shuffle_xor(top,8));
            float scale=exp(peak-top), total=0.0f;
            peak=top;
            for (uint j=0;j<4;j++) for (uint a=0;a<2;a++) {
                float prob=exp(scores[j].thread_elements()[a]-top);
                scores[j].thread_elements()[a]=prob;
                total+=prob;
            }
            total+=simd_shuffle_xor(total,1);
            total+=simd_shuffle_xor(total,8);
            sum=sum*scale+total;
            for (uint i=0;i<16;i++) {
                for (uint a=0;a<2;a++) acc[i].thread_elements()[a]*=scale;
                for (uint j=0;j<4;j++) {
                    uint key=t+8*j;
                    simdgroup_float8x8 b;
                    if (key+8<=count) simdgroup_load(b,values+key*h+i*8,h,0,false);
                    else for (uint a=0;a<2;a++)
                        b.thread_elements()[a]=key+r<count ? values[(key+r)*h+i*8+c+a] : 0.0f;
                    simdgroup_multiply_accumulate(acc[i],scores[j],b,acc[i]);
                }
            }
        }
    }
    for (uint i=0;i<16;i++) {
        for (uint a=0;a<2;a++) acc[i].thread_elements()[a]/=sum;
        if (row+8<=p.elements) simdgroup_store(acc[i],out+first+8*i,pitch,0,false);
        else if (row+r<p.elements) for (uint a=0;a<2;a++)
            out[first+8*i+r*pitch+c+a]=acc[i].thread_elements()[a];
    }
}

// MPSMatrixMultiplication accepts FP16 weights and FP32 activations. Expand
// each weight once per projection instead of once per tile of image rows.
kernel void wm_image_unpack(device half4 *out [[buffer(0)]], device const uint *w [[buffer(1)]],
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

kernel void wm_project_mm(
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

kernel void wm_project_streams(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float4 *norm [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[768];
    wm_dense_tile<64,32,true>(out,x,w,p,tile,tid,sg,mem,norm);
}

// Smaller tiles double the available workgroups for Qwen's narrow
// BF16 projections and use 8 KiB of staging memory per group.
kernel void wm_project_small(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[512];
    wm_dense_tile<32,32>(out,x,w,p,tile,tid,sg,mem);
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
            uint at=((t+row+Step*i)*p.xStep+k+col)/4;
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
        // full FP32 gate expression, exactly where wm_half_input would.
        device half *hidden=reinterpret_cast<device half *>(out);
        for (uint i=0;i<4;i++) for (uint j=0;j<2;j++) {
            simdgroup_half8x8 y;
            for (uint k=0;k<2;k++) {
                float a=acc[i][j].thread_elements()[k], b=acc[i][j+2].thread_elements()[k];
                y.thread_elements()[k]=half(wm_gate_value(a,b));
            }
            simdgroup_store(y,hidden+(t+tm+8*i)*p.outStep+r+tn+8*j,p.outStep,0,false);
        }
    } else for (uint i=0;i<4;i++) for (uint j=0;j<4;j++)
        simdgroup_store(acc[i][j],out+(t+tm+8*i)*p.outStep+r+tn+8*j,p.outStep,0,false);
}

// Round each input once before it is shared by many output tiles.
kernel void wm_half_input(device half4 *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i]=half4(x[i]);
}

kernel void wm_project_fractional(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_FRACTIONAL>(out,x,w,p,tile,tid,sg,mem);
}

kernel void wm_project_nvfp4(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_NVFP4>(out,x,w,p,tile,tid,sg,mem);
}

kernel void wm_gate_fractional(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *up [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_FRACTIONAL,true>(out,x,w,p,tile,tid,sg,mem,up);
}

kernel void wm_gate_nvfp4(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *up [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_NVFP4,true>(out,x,w,p,tile,tid,sg,mem,up);
}

// Muse prompt projections use half operands with FP32 accumulation.
// The staging area also holds a complete 64 by 64 FP32 output tile.
kernel void wm_project_half(
    device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mem[1024];
    if (p.format==WM_FRACTIONAL && !p.stride && p.width%64==0 && (tile.y+1)*64<=p.batch) {
        wm_muse_tile<64,float,WM_FRACTIONAL>(out,reinterpret_cast<device const float4 *>(x),w,p,tile,tid,sg,
                                            reinterpret_cast<threadgroup half4 *>(mem));
        return;
    }
    wm_dense_tile<64,64,false,half,simdgroup_half8x8>(out,x,w,p,tile,tid,sg,mem);
}

// A score tile covers 32 queries and 32 consecutive keys from one head.
// Sliding layers advance the start of the tile with the earliest query.
// Scores are packed with the exact number of visible keys in each row.
kernel void wm_score_mm(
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
kernel void wm_score_blocks(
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
kernel void wm_softmax_blocks(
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


// The four channels share a scale. Aligned quartets never cross
// a packed word, even when the cache stores eight 4-bit values per word.
inline float4 wm_kv_codes(device const float *values, uint i, uint bits, thread float &scale) {
    uint base=(i/32)*(bits+1), shift=(i%32)*bits;
    uint word=as_type<uint>(values[base+1+shift/32])>>(shift%32);
    uint4 codes=(uint4(word)>>(uint4(0,1,2,3)*bits))&((1u<<bits)-1);
    scale=values[base];
    return float4(codes)-float((1u<<(bits-1))-1);
}

inline float4 wm_kv_vector(device const float *values, uint i, uint bits) {
    if (!bits) return *reinterpret_cast<device const float4 *>(values+i);
    float scale;
    float4 codes=wm_kv_codes(values,i,bits,scale);
    return codes*scale;
}

// Qwen's compact list is chronological. Load each vector once for all
// eight heads, leaving the unfinished block out of the full-block loop.
template<uint Bits>
inline void wm_mix_selected(device float *out, device const float *probs, device const float *values,
                            device const float *list, constant wm_params &p, uint2 group, ushort lane) {
    // Round the dequantized vector before the fused probability update.
    // Folding the scale into the probability changes the FP32 result.
    #pragma clang fp contract(off) reassociate(off)
    uint t=group.y, count=WM_QWEN_BUDGET+(p.position+t+1)%4;
    uint h=(group.x/2)*8, channel=(group.x%2)*128+4*lane;
    uint kv=(h/8)*256+channel;
    probs+=t*p.xStep+h*count;
    list+=t*p.wStep;
    float4 result[8]={};
    for (uint base=0;base<WM_QWEN_BUDGET;base+=4) {
        uint key=uint(list[base/4]);
        #pragma unroll
        for (uint i=0;i<4;i++) {
            float4 v=wm_kv_vector(values,(key+i)*p.stride+kv,Bits);
            #pragma unroll
            for (uint j=0;j<8;j++) result[j]=fma(probs[j*count+base+i],v,result[j]);
        }
    }
    for (uint i=WM_QWEN_BUDGET;i<count;i++) {
        uint key=uint(list[WM_QWEN_BUDGET/4])+i%4;
        float4 v=wm_kv_vector(values,key*p.stride+kv,Bits);
        for (uint j=0;j<8;j++) result[j]=fma(probs[j*count+i],v,result[j]);
    }
    for (uint j=0;j<8;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*256+channel)=result[j];
}

kernel void wm_mix_blocks(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], device const float *list [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (p.kvBits==8) wm_mix_selected<8>(out,probs,values,list,p,group,lane);
    else if (p.kvBits==4) wm_mix_selected<4>(out,probs,values,list,p,group,lane);
    else wm_mix_selected<0>(out,probs,values,list,p,group,lane);
}

// Reuse each value vector across four query heads sharing the same KV
// head. All four accumulators still visit the keys in chronological order.
kernel void wm_mix_gqa(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], device const float *mask [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+(p.bidirectional ? p.batch : t+1);
    uint count=p.window ? min(end,p.window) : end;
    uint h=4*(group.x*128/p.width), channel=group.x*128%p.width+4*lane;
    uint kv=h/p.headsPerKV*p.width+channel;
    device const float *a=probs+t*p.xStep+h*count;
    float4 result[4]={};
    if (p.kvBits) {
        // Match the packed wm_mix_values arithmetic on Apple silicon. The
        // compiler scales the first three channels before multiplying by
        // probability and folds the last scale into the probability.
        // A rounding change here can alter later MoE routing decisions.
        #pragma clang fp contract(off) reassociate(off)
        for (uint i=0;i<count;i++) {
            if (p.indexed && !mask[t*p.wStep+i/4]) continue;
            float scale;
            float4 codes=wm_kv_codes(values,i*p.stride+kv,p.kvBits,scale);
            float3 scaled=codes.xyz*scale;
            for (uint j=0;j<4;j++) {
                float prob=a[j*count+i];
                result[j].xyz+=prob*scaled;
                result[j].w+=(prob*scale)*codes.w;
            }
        }
    } else if (p.indexed) {
        // All query heads share one four-key selection mask. A skipped
        // group has exactly zero probability after softmax.
        for (uint base=0;base<count;base+=4) {
            if (!mask[t*p.wStep+base/4]) continue;
            #pragma unroll
            for (uint i=0;i<4;i++) {
                if (base+i>=count) break;
                float4 v=wm_kv_vector(values,(base+i)*p.stride+kv,p.kvBits);
                for (uint j=0;j<4;j++) result[j]+=a[j*count+base+i]*v;
            }
        }
    } else {
        uint slot=wm_slot(end-count,p);
        for (uint i=0;i<count;i++) {
            float4 v=wm_kv_vector(values,slot*p.stride+kv,p.kvBits);
            for (uint j=0;j<4;j++) result[j]+=a[j*count+i]*v;
            if (++slot==p.slots) slot=0;
        }
    }
    for (uint j=0;j<4;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*p.width+channel)=result[j];
}

// A half SIMD group consumes 64 channels for four query heads. Both
// halves share value rows, and adjacent groups cover the other channels.
kernel void wm_muse_mix_prompt(device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
                               device const float4 *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+t+1;
    uint count=p.window ? min(end,p.window) : end;
    uint h=(group.x/2)*8+(lane/16)*4, channel=(group.x%2)*16+lane%16;
    uint kv=h/16*32+channel;
    device const float *a=probs+t*p.xStep+h*count;
    float4 result[4]={};
    uint slot=wm_slot(end-count,p);
    #pragma unroll 4
    for (uint i=0;i<count;i++) {
        float4 v=values[slot*(p.stride/4)+kv];
        for (uint j=0;j<4;j++) result[j]+=a[j*count+i]*v;
        if (++slot==p.slots) slot=0;
    }
    for (uint j=0;j<4;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*128+channel*4)=result[j];
}

// Distribute the exponentials across 16 SIMD groups. The first group
// sums them in the same lane order as the single-group softmax.
kernel void wm_softmax_wide(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                            constant wm_params &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint n=p.position+group.y+1;
    if (p.window) n=min(n,p.window);
    x+=group.y*p.xStep+group.x*n;
    out+=group.y*p.outStep+group.x*n;
    threadgroup float data[513];
    float peak=-3.4028234e38f;
    for (uint i=tid;i<n;i+=512) peak=max(peak,x[i]);
    peak=simd_max(peak);
    if (!(tid%32)) data[tid/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max(data[tid%16]);
    float sum=0;
    for (uint base=0;base<n;base+=512) {
        uint i=base+tid;
        float v=i<n ? exp(x[i]-peak) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        data[tid]=v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<32) for (uint j=0;j<512;j+=32) sum+=data[j+tid];
        if (i<n) out[i]=v;
    }
    if (tid<32) {
        sum=simd_sum(sum);
        if (!tid) data[512]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=data[512];
    for (uint i=tid;i<n;i+=512) out[i]/=sum;
}

kernel void wm_conv8(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float4 *weights [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    uint2 coord [[thread_position_in_grid]]) {
    uint i=coord.x, start=coord.y*8;
    if (i>=p.width) return;
    if (p.stride==3) {
        wm_conv_strip<3>(out,x,weights[i],p,i,coord.y);
        return;
    }
    float4 taps=weights[i];
    device float *ring=out+p.state+i;
    float3 prev;
    for (uint j=0;j<3;j++) {
        uint lag=j+1;
        prev[j]=start ? x[(start-lag)*p.xStep+i] :
                p.position>=lag ? ring[((p.position-lag)%3)*p.width] : 0.0f;
    }
    for (uint t=start;t<min(start+8,p.batch);t++) {
        float raw=x[t*p.xStep+i];
        float v=raw*taps.w;
        v+=prev.x*taps.z;
        v+=prev.y*taps.y;
        v+=prev.z*taps.x;
        out[t*p.outStep+i]=wm_silu_f(v);
        prev=float3(raw,prev.xy);
    }
    if (!start) for (uint j=0;j<3;j++) {
        uint t=p.batch-1-j;
        ring[((p.position+t)%3)*p.width]=x[t*p.xStep+i];
    }
}

// Each lane in an Apple SIMD matrix holds two adjacent columns of one
// row. Reorder K in both operands so a packed word feeds four multiplies
// without threadgroup staging. Dense blocks use 16 output channels.
// A short expert list uses eight, with a second matrix for Qwen's gate.
#if defined(WM_MATRIX)
template<uint T, bool Routed, bool Pair>
inline void wm_fragment_tile(
    device float *out, device const float4 *x, device const uint *w,
    constant wm_params &p, uint base, ushort lane, uint count,
    device const uint *slots, uint expert) {
    constexpr uint R=Routed && !Pair ? 1 : 2;
    const uint r=((lane>>2)&4u)+((lane>>1)&3u), c=((lane>>1)&4u)+2*(lane&1u);
    const uint row=base+r;
    const uint first=row+(Routed ? expert*(Pair?2:1)*p.stride : 0);
    uint input[T][2];
    simdgroup_float8x8 acc[R][T];
    for (uint t=0;t<T;t++) {
        for (uint i=0;i<2;i++) {
            uint token=min(8*t+c+i,count-1);
            uint slot=Routed ? slots[token] : token;
            uint src=Routed && !p.headsPerKV ? slot/(p.yStep/2) : slot;
            input[t][i]=src*(Routed ? p.width : p.xStep)/4+r;
        }
        for (uint j=0;j<R;j++) acc[j][t]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    for (uint k=0;k<p.width;k+=32) {
        float4 lo[R], hi[R], a[T], b[T];
        #pragma unroll
        for (uint t=0;t<T;t++) {
            a[t]=x[input[t][0]+k/4];
            b[t]=x[input[t][1]+k/4];
        }
        #pragma unroll
        for (uint j=0;j<R;j++) {
            uint idx=((first+(Pair?p.stride:8)*j)*p.width+k)/8+c/2;
            uint word=w[idx];
            if ((!Routed && p.format==WM_NVFP4) || (Routed && !Pair && p.format==WM_MXFP4)) {
                float scale;
                if (Routed) {
                    uint e=(w[p.elements/8+idx/16]>>(8*((idx/4)%4)))&255u;
                    scale=e ? wm_float(e<<23) : 0x1p-127f;
                } else {
                    scale=wm_nv_scale(w,idx*8,p.elements);
                }
                lo[j]=wm_e2m1x4(word,scale);
                hi[j]=wm_e2m1x4(word>>16,scale);
            } else {
                wm_affine s=wm_affine4(w,idx,p);
                lo[j]=wm_unpack4(word,s.scale,s.bias);
                hi[j]=wm_unpack4(word>>16,s.scale,s.bias);
            }
        }
        #pragma unroll
        for (uint i=0;i<4;i++) {
            simdgroup_float8x8 v[T];
            #pragma unroll
            for (uint t=0;t<T;t++) {
                v[t].thread_elements()[0]=a[t][i];
                v[t].thread_elements()[1]=b[t][i];
            }
            #pragma unroll
            for (uint j=0;j<R;j++) {
                simdgroup_float8x8 u;
                u.thread_elements()[0]=lo[j][i];
                u.thread_elements()[1]=hi[j][i];
                #pragma unroll
                for (uint t=0;t<T;t++) simdgroup_multiply_accumulate(acc[j][t],u,v[t],acc[j][t]);
            }
        }
    }
    for (uint t=0;t<T;t++) for (uint i=0;i<2;i++) {
        uint token=c+8*t+i;
        if (token>=count) continue;
        if (Routed) {
            float v=acc[0][t].thread_elements()[i];
            if (Pair) v=wm_silu_f(v)*acc[1][t].thread_elements()[i];
            else if (!p.headsPerKV) {
                v=max(0.0f,16.0f*tanh(v/16.0f));
                v*=v;
            }
            out[slots[token]*p.stride+row]=v;
        } else {
            uint dst=token*p.outStep+wm_slot(p.position+token,p)*p.stride+row;
            for (uint j=0;j<R;j++) out[dst+8*j]=acc[j][t].thread_elements()[i];
        }
    }
}

kernel void wm_project_fragment(
    device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    if (p.batch<=8) wm_fragment_tile<1,false,false>(out,x,w,p,tile*16,lane,p.batch,nullptr,0);
    else wm_fragment_tile<2,false,false>(out,x,w,p,tile*16,lane,p.batch,nullptr,0);
}
#endif
