// Distribute the exponentials across 16 SIMD groups. The first group
// sums them in the same lane order as the single-group softmax.
kernel void wm_attention_softmax_wide(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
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
