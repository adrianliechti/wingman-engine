// Split a fused projection into bias-adjusted rows. Keys and values
// use an absolute cache stride, queries use the ordinary batch pitch.
WM_KERNEL(wm_projection_slice_bias) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        uint j=p.headsPerKV+i;
        out[p.position*p.stride+i]=x[j]+y[j];
    }
}
