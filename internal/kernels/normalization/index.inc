// DSA applies LayerNorm with both gain and bias. Only the normalized key
// has a persistent slot. Queries are transient, one per token in the batch.
WM_KERNEL(wm_normalization_index) {
    float mean=0, variance=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) mean+=x[i];
    mean=wm_sum(mean)/float(p.width);
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float centered=x[i]-mean;
        variance+=centered*centered;
    }
    float scale=1.0f/sqrt(wm_sum(variance)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[p.position*p.stride+i]=(x[i]-mean)*scale*y[i]+wm_float(w[i]);
}
