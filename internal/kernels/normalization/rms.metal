// Stage each row cooperatively, keeping the original 32 partial sums and
// reduction order. The scale follows the row in threadgroup memory.
template<uint Width>
inline float wm_row_scale(threadgroup float *v,ushort tid,float eps) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        float ss=0;
        #pragma unroll 16
        for (uint j=tid;j<Width;j+=32) ss+=v[j]*v[j];
        float scale=1.0f/sqrt(wm_sum(ss)/float(Width)+eps);
        if (!tid) v[Width]=scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v[Width];
}

template<uint Width>
inline void wm_parallel_rms(device float *out,device const float *x,device const float *gain,constant wm_params &p,
                            uint2 group,ushort tid,threadgroup float *v) {
    uint offset=group.x*Width;
    uint t=p.first+group.y;
    x+=t*p.xStep+offset;out+=t*p.outStep+offset;
    #pragma unroll
    for (uint i=tid;i<Width;i+=512) v[i]=x[i];
    float inv=wm_row_scale<Width>(v,tid,p.eps);
    #pragma unroll
    for (uint i=tid;i<Width;i+=512)
        out[i]=v[i]*inv*(p.headsPerKV==1 ? 1.0f : p.headsPerKV==2 ? gain[t*p.yStep+offset+i] : 1.0f+gain[t*p.yStep+offset+i]);
}

kernel void wm_normalization_rms_wide(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *gain [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    threadgroup float *values [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    if (p.width==6656) wm_parallel_rms<6656>(out,x,gain,p,group,tid,values);
    else if (p.width==3072) wm_parallel_rms<3072>(out,x,gain,p,group,tid,values);
    else wm_parallel_rms<2048>(out,x,gain,p,group,tid,values);
}
