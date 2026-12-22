// Four low-rank projections feed one stream mix. The normalized residual
// is read directly instead of materializing all four gate vectors.
kernel void wm_projection_streams_mix4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *norm [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=p.first+group.y, r=group.x, h=p.groups/4;
    uint4 rows=r+h*uint4(0,1,2,3);
    float4 g=wm_sum4(wm_affine_rows(w,x+t*p.xStep,rows,p,lane));
    if (!lane) {
        float value=0;
        for (uint i=0;i<4;i++) value+=norm[t*4*h+rows[i]]*wm_sigmoid(g[i]);
        out[t*h+r]=value*0.25f;
    }
}
