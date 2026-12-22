WM_KERNEL(wm_attention_mistral_index) {
    if (p.position<p.stride || row>p.position) return;
    float score=0;
    for (uint h=0;h<p.headsPerKV;h++) {
        float dot=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) dot+=x[h*p.width+i]*y[row*p.width+i];
        // The common positive scale does not affect the ranking.
        score+=wm_float(w[h])*fmax(0.0f,wm_sum(dot));
    }
    if (!lane) out[row]=score;
}

// Convert a monotonically ordered integer back to a float. Unlike Qwen's
// block scores, the head weights here can make a key's score negative.
WM_INLINE float wm_m_cutoff(uint key) {
    return wm_float(key&0x80000000u ? key^0x80000000u : ~key);
}

WM_KERNEL(wm_attention_mistral_select) {
    if (p.position<p.stride) return;
    uint count=p.position+1, low=0x00800000u, high=0xff7fffffu;
    while (low<high) {
        uint mid=low+(high-low+1)/2;
        float threshold=wm_m_cutoff(mid);
        uint hits=0;
        for (uint i=lane;i<count;i+=WM_LANES) hits+=uint(x[i]>=threshold);
        if (wm_sum(float(hits))>=float(p.stride)) low=mid;
        else high=mid-1;
    }
    float cutoff=wm_m_cutoff(low);
    uint greater=0;
    for (uint i=lane;i<count;i+=WM_LANES) greater+=uint(x[i]>cutoff);
    uint remaining=p.stride-uint(wm_sum(float(greater))), total=0;
    // Resolve ties by earliest absolute position. Compact in causal order
    // so both attention passes visit exactly the same subset of the cache.
    for (uint base=0;base<count;base+=WM_LANES) {
        uint i=base+lane;
        bool equal=i<count && x[i]==cutoff;
#if defined(__CUDACC__)
        uint ties=__ballot_sync(0xffffffff,equal);
        uint rank=__popc(ties&((1u<<lane)-1u)), n=__popc(ties);
#elif defined(__METAL_VERSION__)
        uint rank=simd_prefix_exclusive_sum(uint(equal)), n=simd_sum(uint(equal));
#else
        uint rank=0, n=uint(equal);
#endif
        bool keep=i<count && (x[i]>cutoff || (equal && rank<remaining));
        remaining-=remaining<n ? remaining : n;
#if defined(__CUDACC__)
        uint taken=__ballot_sync(0xffffffff,keep);
        uint offset=__popc(taken&((1u<<lane)-1u)), size=__popc(taken);
#elif defined(__METAL_VERSION__)
        uint offset=simd_prefix_exclusive_sum(uint(keep)), size=simd_sum(uint(keep));
#else
        uint offset=0, size=uint(keep);
#endif
        if (keep) out[total+offset]=float(i);
        total+=size;
    }
}
