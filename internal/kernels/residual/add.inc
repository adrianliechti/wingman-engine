WM_KERNEL(wm_residual_add) {
    float scale=p.headsPerKV ? wm_float(w[0]) : 1.0f;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i] = (x[i]+y[p.stride ? i%p.stride : i])*scale;
}
