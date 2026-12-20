// Mistral 5 Nano wide residual read and gated update.
WM_KERNEL(wm_m_read) {
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) {
        float v=0;
        for (uint j=0;j<p.stride;j++) v+=x[j*p.width+i]*wm_sigmoid(y[j]);
        out[i]=v;
    }
}
WM_KERNEL(wm_m_write) {
    float keep=1.0f-0.1f*wm_sigmoid(-wm_float(w[row]));
    float gain=2.0f*wm_sigmoid(y[row]);
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) {
        uint j=row*p.width+i;
        out[j]=keep*out[j]+gain*x[i];
    }
}
WM_KERNEL(wm_m_sqrelu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float v=fmax(0.0f,16.0f*tanh(x[i]/16.0f));
        out[i]=v*v;
    }
}
WM_KERNEL(wm_m_qkv) {
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) out[i]=x[i];
    for (uint i=lane;i<p.stride;i+=WM_ROW_THREADS) out[p.width+i]=y[i];
    for (uint i=lane;i<p.headsPerKV;i+=WM_ROW_THREADS) out[p.width+p.stride+i]=wm_float(w[i]);
}

// One warp owns one output channel. Decay once per token, then apply
// the three ordered rank-one updates before contracting with the query.
WM_KERNEL(wm_m_gdp) {
    uint h=row/p.stride, steps=p.headsPerKV, heads=p.groups/p.stride;
    uint qdim=heads*p.width;
    WM_DEVICE float *memory=out+p.state+row*p.width;
    float state[128/WM_LANES];
    for (uint i=lane;i<p.width;i+=WM_LANES)
        state[i/WM_LANES]=p.position ? memory[i] : 0.0f;
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
        float decay=y[t*p.yStep+h];
        for (uint i=lane;i<p.width;i+=WM_LANES) state[i/WM_LANES]*=decay;
        for (uint u=0;u<steps;u++) {
            uint part=h*steps+u, k=qdim+part*p.width;
            float target=input[qdim*(steps+1)+part*p.stride+row%p.stride];
            float beta=wm_sigmoid(wm_float(w[t*p.wStep+part]));
            float pred=0;
            for (uint i=lane;i<p.width;i+=WM_LANES) pred+=state[i/WM_LANES]*input[k+i];
            float delta=(target-wm_sum(pred))*beta;
            for (uint i=lane;i<p.width;i+=WM_LANES) state[i/WM_LANES]+=input[k+i]*delta;
        }
        if (p.undo && !t) {
            for (uint i=lane;i<p.width;i+=WM_LANES) memory[p.undo+i]=state[i/WM_LANES];
        }
        float v=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) v+=state[i/WM_LANES]*input[h*p.width+i];
        v=wm_sum(v);
        if (!lane) out[t*p.outStep+row]=v/sqrt(float(p.width));
    }
    for (uint i=lane;i<p.width;i+=WM_LANES) memory[i]=state[i/WM_LANES];
}

// Selection uses an additive balancing bias. The mixing weights use
// the original sigmoid scores and the checkpoint's routed scale.
WM_KERNEL(wm_m_route) {
    float previous=0, sum=0;
    uint last=0;
    for (uint i=0;i<p.stride;i++) {
        float peak=-3.4028234e38f;
        uint best=p.width;
        for (uint j=lane;j<p.width;j+=WM_LANES) {
            float score=wm_sigmoid(x[j])+y[j];
            if (i && (score>previous || (score==previous && j<=last))) continue;
            if (score>peak) {peak=score; best=j;}
        }
        previous=wm_max(peak);
        last=uint(-wm_max(-float(peak==previous ? best : p.width)));
        float value=wm_sigmoid(x[last]);
        sum+=value;
        if (!lane) {out[2*i]=float(last); out[2*i+1]=value;}
    }
    if (!lane) for (uint i=0;i<p.stride;i++) out[2*i+1]*=(p.queryScale!=0.f ? p.queryScale : 3.16f)/sum;
}

// DSA applies LayerNorm with both gain and bias. Only the normalized key
// has a persistent slot. Queries are transient, one per token in the batch.
WM_KERNEL(wm_m_norm) {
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

WM_KERNEL(wm_m_index) {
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

WM_KERNEL(wm_m_select) {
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
