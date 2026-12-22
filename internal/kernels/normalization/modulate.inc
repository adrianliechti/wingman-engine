// A timestep supplies four consecutive vectors. Even indices scale
// mean-centered LayerNorm, odd indices gate a residual into the hidden row.
WM_KERNEL(wm_normalization_modulate) {
    uint h=p.width;
    if (p.state&1) {
        for (uint i=row*WM_LANES+lane;i<h;i+=p.groups*WM_LANES)
            out[i]=x[i]+y[i]*wm_float(w[p.state*h+i]);
        return;
    }
    float mean=0.0f, ss=0.0f;
    for (uint i=lane;i<h;i+=WM_LANES) mean+=x[i];
    mean=wm_sum(mean)/float(h);
    for (uint i=lane;i<h;i+=WM_LANES) {
        float a=x[i]-mean;
        ss+=a*a;
    }
    float inv=1.0f/sqrt(wm_sum(ss)/float(h)+p.eps);
    for (uint i=lane;i<h;i+=WM_LANES)
        out[i]=(x[i]-mean)*inv*wm_float(w[p.state*h+i]);
}
