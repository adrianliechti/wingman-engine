// Stage the updated stream once for the residual and its normalization.
kernel void wm_residual_streams_inject_rms(
    device float *residual [[buffer(0)]],device const float *x [[buffer(1)]],
    device const float *gates [[buffer(2)]],device const float *gain [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],device float *out [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[2049];
    uint t=group.y, offset=group.x*2048, base=t*p.outStep+offset;
    float gate=2.0f*wm_sigmoid(gates[t*p.yStep+group.x]/4.0f);
    #pragma unroll
    for (uint i=tid;i<2048;i+=512)
        v[i]=residual[base+i]=residual[base+i]+gate*x[t*p.xStep+i];
    float inv=wm_row_scale<2048>(v,tid,p.eps);
    #pragma unroll
    for (uint i=tid;i<2048;i+=512) out[base+i]=v[i]*inv*(1.0f+gain[offset+i]);
}

#if defined(WM_EXPERIMENTS)
// Four residual streams, two SIMD groups per stream. The old gates must
// all be read before the next block's four gates replace them.
kernel void wm_residual_streams_norm(
    device float4 *residual [[buffer(0)]], device const float4 *block [[buffer(1)]],
    device float *gates [[buffer(2)]], device const float4 *gain [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], device float4 *normed [[buffer(6)]],
    device const uint2 *inject [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float squares[8];
    threadgroup float4 partial[8];
    uint stream=sg/2, width=p.width/4;
    uint base=token*p.width+stream*width;
    float g=2.0f*wm_sigmoid(gates[4*token+stream]*0.25f);
    float4 values[8];
    float ss=0.0f;
    for (uint j=0;j<8;j++) {
        uint col=(tid%64)+64*j;
        if (col>=width) break;
        float4 v=residual[base+col]+g*block[token*width+col];
        residual[base+col]=v;
        values[j]=v;
        ss+=dot(v,v);
    }
    ss=simd_sum(ss);
    if (!lane) squares[sg]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float scale=rsqrt((squares[2*stream]+squares[2*stream+1])/float(p.width)+p.eps);
    float4 products=0.0f;
    for (uint j=0;j<8;j++) {
        uint col=(tid%64)+64*j;
        if (col>=width) break;
        uint offset=stream*width+col;
        float4 u=values[j]*scale*(1.0f+gain[offset]);
        normed[base+col]=u;
        for (uint r=0;r<4;r++) products[r]+=dot(u,wm_bfloat4(inject[r*p.width+offset]));
    }
    products=wm_sum4(products);
    if (!lane) partial[sg]=products;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<4) {
        float gate=0.0f;
        for (uint i=0;i<8;i++) gate+=partial[i][tid];
        gates[4*token+tid]=gate;
    }
}
#endif
