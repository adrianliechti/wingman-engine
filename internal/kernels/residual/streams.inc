WM_KERNEL(wm_residual_streams_mix) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float v=0;
        for (uint j=0;j<p.stride;j++) {
            uint k=j*p.width+i;
            v+=x[k]*wm_sigmoid(y[k]);
        }
        out[i]=v/float(p.stride);
    }
}

WM_KERNEL(wm_residual_streams_inject) {
    float gate=2.0f*wm_sigmoid(y[row]/float(p.stride));
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) out[row*p.width+i]+=gate*x[i];
}
