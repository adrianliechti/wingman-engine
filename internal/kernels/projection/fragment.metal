// Each lane in an Apple SIMD matrix holds two adjacent columns of one
// row. Reorder K in both operands so a packed word feeds four multiplies
// without threadgroup staging. Dense blocks use 8 or 16 output channels.
// A short expert list uses eight, with a second matrix for Qwen's gate.
#if defined(WM_MATRIX)
template<uint T, bool Routed, bool Pair, uint DenseRows=2>
inline void wm_fragment_tile(
    device float *out, device const float4 *x, device const uint *w,
    constant wm_params &p, uint base, ushort lane, uint count,
    device const uint *slots, uint expert) {
    constexpr uint R=Routed ? (Pair ? 2 : 1) : DenseRows;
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
            if ((!Routed && p.format==WM_NVFP4) || (Routed && !Pair && p.format==WM_MXFP4) ||
                (Routed && p.format==WM_ROUTED_NVFP4)) {
                float scale;
                if (Routed && p.format==WM_ROUTED_NVFP4) {
                    scale=wm_nv_factor(w,idx*8,p.elements)*wm_nv_block(w,idx*8,p.elements);
                } else if (Routed) {
                    uint e=(w[p.elements/8+idx/16]>>(8*((idx/4)%4)))&255u;
                    scale=e ? wm_float(e<<23) : 0x1p-127f;
                } else {
                    scale=wm_nv_scale(w,idx*8,p.elements);
                }
                lo[j]=Routed ? wm_e2m1x4(word,scale) : wm_e2m1_lookup(word)*scale;
                hi[j]=Routed ? wm_e2m1x4(word>>16,scale) : wm_e2m1_lookup(word>>16)*scale;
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
            if (Pair) v=wm_expert_gate(v,p)*acc[1][t].thread_elements()[i];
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

kernel void wm_projection_dense_fragment(
    device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    if (p.batch<=8) wm_fragment_tile<1,false,false>(out,x,w,p,tile*16,lane,p.batch,nullptr,0);
    else wm_fragment_tile<2,false,false>(out,x,w,p,tile*16,lane,p.batch,nullptr,0);
}

// Smaller projections need more independent SIMD groups. Use one
// output matrix per group and preserve the exact K reduction order.
kernel void wm_projection_dense_fragment8(
    device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    if (p.batch<=8) wm_fragment_tile<1,false,false,1>(out,x,w,p,tile*8,lane,p.batch,nullptr,0);
    else wm_fragment_tile<2,false,false,1>(out,x,w,p,tile*8,lane,p.batch,nullptr,0);
}
#endif
