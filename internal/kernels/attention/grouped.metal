#if defined(WM_MATRIX)
// One SIMD group keeps eight 128-wide queries and their outputs in registers.
// Stream 32 keys at a time through both products, including the short final
// tile of the prompt. Lanes differing by bits 0 and 3 share a matrix row.
kernel void wm_attention_grouped_tile128(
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
#endif
