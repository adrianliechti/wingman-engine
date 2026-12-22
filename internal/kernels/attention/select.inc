WM_KERNEL(wm_attention_select_blocks) {
    uint count=(p.position+1)/4;
    if (count<=p.stride) {
        for (uint i=lane;i<=count;i+=WM_LANES) out[i]=1.0f;
        return;
    }
    // Nonnegative IEEE floats are ordered by their bits. Search for the
    // largest threshold with at least the requested number of groups.
    uint low=0,high=0x7f7fffff;
    while (low<high) {
        uint mid=low+(high-low+1)/2;
        float hits=0;
        for (uint i=lane;i<count;i+=WM_LANES) hits+=(x[i]>=wm_float(mid)) ? 1.0f : 0.0f;
        if (wm_sum(hits)>=float(p.stride)) low=mid;
        else high=mid-1;
    }
#if defined(__CUDACC__) || defined(__METAL_VERSION__)
    // Keep ties in chronological order. Each SIMD group ranks 32
    // candidates at a time, so no lane has to scan the full table.
    float cutoff=wm_float(low);
    uint greater=0;
    for (uint i=lane;i<count;i+=32) greater+=uint(x[i]>cutoff);
    uint remaining=p.stride-uint(wm_sum(float(greater)));
    for (uint base=0;base<count;base+=32) {
        uint i=base+lane;
        bool equal=i<count && x[i]==cutoff;
#if defined(__CUDACC__)
        uint bits=__ballot_sync(0xffffffff,equal);
        uint rank=__popc(bits&((1u<<lane)-1u));
        uint ties=__popc(bits);
#else
        uint rank=simd_prefix_exclusive_sum(uint(equal));
        uint ties=simd_sum(uint(equal));
#endif
        if (i<count) out[i]=x[i]>cutoff || (equal && rank<remaining) ? 1.0f : 0.0f;
        remaining-=min(remaining,ties);
    }
    if (!lane) out[count]=1.0f;
#else
    if (lane==0) {
        float cutoff=wm_float(low);
        uint remaining=p.stride;
        for (uint i=0;i<count;i++) {
            bool keep=x[i]>cutoff;
            out[i]=keep ? 1.0f : 0.0f;
            if (keep) remaining--;
        }
        for (uint i=0;i<count && remaining;i++) {
            if (x[i]==cutoff) { out[i]=1.0f; remaining--; }
        }
        out[count]=1.0f;
    }
#endif
}
