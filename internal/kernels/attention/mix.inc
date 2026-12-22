WM_KERNEL(wm_attention_mix) {
    uint count=wm_visible(p), first=p.position+1-count;
    uint h = row / p.width;
    uint v = (h / p.headsPerKV) * p.width + row % p.width;
    float sum = 0;
    for (uint i=lane; i<count; i+=WM_LANES) {
        uint key=p.indexed==WM_SELECTED_KEYS && first ? uint(wm_float(w[i])) : first+i;
        sum += x[h*count+i] * wm_kv(y,wm_slot(key,p)*p.stride+v,p.kvBits);
    }
    sum = wm_sum(sum);
    if (lane == 0) out[row] = sum;
}
