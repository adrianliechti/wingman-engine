#if defined(WM_MATRIX)
// Image encoders attend to every patch of a frame. Each SIMD group computes
// eight queries of one head. The threadgroup shares every tile of 32 keys,
// because reading them again for each group is limited by memory bandwidth.
// N is the head width in units of eight. Lanes differing by bits 0 and 3
// share a matrix row, as in the grouped kernel.
template<uint N>
static inline void wm_image_tile(device float *out, device const float *x, device const float *k,
                                 device const float *v, constant wm_params &p, threadgroup float4 *tile,
                                 uint2 block, uint lane, uint group, uint groups) {
    const uint width=8*N, quads=width/4;
    uint pitch=p.slots*width, row=(block.x*groups+group)*8, first=row*pitch+block.y*width;
    uint base=block.y/p.headsPerKV*width;
    uint r=((lane>>2)&4u)+((lane>>1)&3u), c=((lane>>1)&4u)+2*(lane&1u);
    simdgroup_float8x8 q[N], acc[N];
    for (uint i=0;i<N;i++) {
        for (uint a=0;a<2;a++)
            q[i].thread_elements()[a]=row+r<p.elements ? x[first+8*i+r*pitch+c+a] : 0.0f;
        acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }
    threadgroup float *keys=(threadgroup float *)tile, *values=keys+32*width;
    float peak=-3.4028234e38f, sum=0.0f;
    for (uint t=0;t<p.state;t+=32) {
        for (uint i=group*32+lane;i<32*quads;i+=groups*32) {
            uint key=t+i/quads, from=key*p.stride+base+i%quads*4;
            tile[i]=key<p.state ? *(device const float4 *)(k+from) : float4(0.0f);
            tile[32*quads+i]=key<p.state ? *(device const float4 *)(v+from) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scores[4];
        float top=peak;
        for (uint j=0;j<4;j++) {
            scores[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
            for (uint i=0;i<N;i++) {
                simdgroup_float8x8 b;
                simdgroup_load(b,keys+j*8*width+i*8,width,0,true);
                simdgroup_multiply_accumulate(scores[j],q[i],b,scores[j]);
            }
            for (uint a=0;a<2;a++) {
                float s=t+8*j+c+a<p.state ? scores[j].thread_elements()[a]*p.queryScale : -3.4028234e38f;
                scores[j].thread_elements()[a]=s;
                top=max(top,s);
            }
        }
        top=max(top,simd_shuffle_xor(top,1));
        top=max(top,simd_shuffle_xor(top,8));
        // Rescale the running softmax when this tile has a new maximum.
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
        for (uint i=0;i<N;i++) {
            for (uint a=0;a<2;a++) acc[i].thread_elements()[a]*=scale;
            for (uint j=0;j<4;j++) {
                simdgroup_float8x8 b;
                simdgroup_load(b,values+j*8*width+i*8,width,0,false);
                simdgroup_multiply_accumulate(acc[i],scores[j],b,acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row+r<p.elements) for (uint i=0;i<N;i++) for (uint a=0;a<2;a++)
        out[first+8*i+r*pitch+c+a]=acc[i].thread_elements()[a]/sum;
}

#define WM_IMAGE_ATTENTION(name, D) \
kernel void name( \
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const float *k [[buffer(2)]], device const float *v [[buffer(3)]], \
    constant wm_params &p [[buffer(4)]], threadgroup float4 *tile [[threadgroup(0)]], \
    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
    uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) { \
    wm_image_tile<D/8>(out,x,k,v,p,tile,block,lane,group,groups); \
}
WM_IMAGE_ATTENTION(wm_attention_image_64, 64)
WM_IMAGE_ATTENTION(wm_attention_image_72, 72)
WM_IMAGE_ATTENTION(wm_attention_image_96, 96)
WM_IMAGE_ATTENTION(wm_attention_image_128, 128)
#undef WM_IMAGE_ATTENTION
#endif
