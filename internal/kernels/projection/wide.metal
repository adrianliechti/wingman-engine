#if defined(WM_EXPERIMENTS)
// Split the long BF16 control projections across four SIMD groups per
// row. The final reduction is local to the threadgroup.
kernel void wm_projection_wide_bf16(
    device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device const uint2 *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float parts[4];
    uint t=p.first+group.y, width=p.width/4;
    float4 sum=0.0f;
    for (uint i=tid;i<width;i+=128)
        sum+=x[t*(p.xStep/4)+i]*wm_bfloat4(w[group.x*width+i]);
    float v=simd_sum(dot(sum,float4(1.0f)));
    if (!lane) parts[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) out[t*p.outStep+group.x]=parts[0]+parts[1]+parts[2]+parts[3];
}
#endif
