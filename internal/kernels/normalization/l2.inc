WM_KERNEL(wm_normalization_l2) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)+1e-6f);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[start+i]=x[start+i]*scale;
}
