WM_KERNEL(wm_attention_score) {
    uint count=wm_visible(p);
    if (row >= p.groups*count) return;
    uint h = row / count;
    uint t = p.position+1-count + row % count;
    if (p.indexed==WM_SELECTED_KEYS) {
        if (p.position>=count) t=uint(wm_float(w[row%count]));
    } else if (p.indexed==WM_BLOCK_MASK && wm_float(w[t/4]) == 0.0f) {
        if (lane == 0) out[row] = -3.4028234e38f;
        return;
    }
    uint k = wm_slot(t,p) * p.stride + (h / p.headsPerKV) * p.width;
    float score = 0;
    for (uint i=lane; i<p.width; i+=WM_LANES) score += x[h*p.width+i]*wm_kv(y,k+i,p.kvBits);
    score = wm_sum(score);
    if (lane == 0) out[row] = score / sqrt(float(p.width));
}
