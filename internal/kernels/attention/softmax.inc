WM_KERNEL(wm_attention_softmax) {
    uint count=wm_visible(p);
    uint start = row * count;
    float peak = -3.4028234e38f;
    for (uint i=lane; i<count; i+=WM_LANES) peak = fmax(peak, x[start+i]);
    peak = wm_max(peak);
    float sum = 0;
    for (uint i=lane; i<count; i+=WM_LANES) {
        float v = exp(x[start+i]-peak);
        out[start+i] = v;
        sum += v;
    }
    sum = wm_sum(sum);
    for (uint i=lane; i<count; i+=WM_LANES) out[start+i] /= sum;
}
