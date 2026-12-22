// A depth-attention bank contains normalized residuals, contiguous per
// token. On a block boundary the partial slot becomes a permanent slot.
WM_KERNEL(wm_residual_inkling_push) {
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[i]*x[i];
    float gain=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[p.stride*p.width+i]=gain*x[i];
}

WM_KERNEL(wm_residual_inkling_depth) {
    WM_DEVICE const float *query=y+p.headsPerKV*p.width;
    float scores[9], peak=-3.4028234e38f;
    for (uint r=0;r<p.stride;r++) {
        float sum=0;
        for (uint j=lane;j<p.width;j+=WM_LANES) sum+=x[r*p.width+j]*query[j];
        scores[r]=wm_sum(sum)/sqrt(float(p.width));
        peak=fmax(peak,scores[r]);
    }
    float den=0;
    for (uint r=0;r<p.stride;r++) {
        scores[r]=exp(scores[r]-peak);
        den+=scores[r];
    }
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float sum=0;
        for (uint r=0;r<p.stride;r++) sum+=x[r*p.width+j]*(scores[r]/den);
        out[j]=sum;
    }
}

WM_KERNEL(wm_residual_inkling_join) {
    WM_DEVICE const float *v=row ? y : x;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=v[i]*v[i];
    float gain=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[row*p.width+i]=gain*v[i];
}

WM_KERNEL(wm_residual_inkling_control) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i]=(1.f-tanh(wm_float(w[i])))*out[i]+tanh(y[i])*x[i];
}
