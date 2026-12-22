// Add a learned relative-position bias to nearby keys. The sink has
// a zero value, so only the softmax denominator needs its probability.
WM_KERNEL(wm_attention_inkling_softmax) {
    uint n=wm_visible(p);
    WM_DEVICE float *scores=out+row*n;
    float peak=y[row];
    for (uint i=lane;i<n;i+=WM_LANES) {
        uint lag=n-1-i;
        float bias=0;
        if (lag<p.stride) {
            for (uint j=0;j<16;j++) bias+=x[row*16+j]*wm_float(w[j*p.stride+lag]);
        }
        scores[i]+=bias;
        peak=fmax(peak,scores[i]);
    }
    peak=wm_max(peak);
    float sum=0;
    for (uint i=lane;i<n;i+=WM_LANES) {
        scores[i]=exp(scores[i]-peak);
        sum+=scores[i];
    }
    sum=wm_sum(sum)+exp(y[row]-peak);
    for (uint i=lane;i<n;i+=WM_LANES) scores[i]/=sum;
}
