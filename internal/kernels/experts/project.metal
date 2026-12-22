kernel void wm_experts_project_in4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *chosen [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, r=group.x*2;
    uint expert=uint(chosen[t*p.yStep+2*(r/p.stride)]);
    uint base=2*expert*p.stride+r%p.stride;
    uint4 rows=base+uint4(0,1,p.stride,p.stride+1);
    float4 gu=wm_sum4(wm_affine_rows(w,x+t*p.xStep,rows,p,lane));
    if (!lane) {
        out[t*p.outStep+r]=wm_expert_gate(gu.x,p)*gu.z;
        out[t*p.outStep+r+1]=wm_expert_gate(gu.y,p)*gu.w;
    }
}
