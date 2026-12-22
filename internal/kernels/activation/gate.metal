#if defined(WM_MATRIX)
kernel void wm_activation_gate_fractional(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *up [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_FRACTIONAL,true>(out,x,w,p,tile,tid,sg,mem,up);
}

kernel void wm_activation_gate_nvfp4(
    device float *out [[buffer(0)]], device const half4 *x [[buffer(1)]],
    device const uint *up [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 mem[(128+64)*16];
    wm_muse_tile<128,half,WM_NVFP4,true>(out,x,w,p,tile,tid,sg,mem,up);
}
#endif
