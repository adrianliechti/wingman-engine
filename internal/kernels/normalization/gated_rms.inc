WM_KERNEL(wm_normalization_gated_rms) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[start+i]=x[start+i]*scale*wm_float(w[i])*wm_sigmoid(y[start+i]);
}
