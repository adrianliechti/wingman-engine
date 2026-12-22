WM_KERNEL(wm_normalization_rms) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    if (p.queryScale>0) scale*=p.queryScale;
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[start+i]=x[start+i]*scale*(p.headsPerKV==1 ? 1.0f :
            (p.headsPerKV==2 ? y[start+i] : 1.0f+y[start+i]));
}
