#if defined(__CUDACC__) || defined(__METAL_VERSION__)
// Map floats to ascending unsigned ranks. Reserve zero for masked and
// padded entries, and the highest rank for an invalid distribution.
WM_INLINE uint wm_sampling_rank(float v) {
    uint bits=wm_bits(v);
    if (bits==0xff800000u) return 0;
    if ((bits&0x7fffffffu)>=0x7f800000u) return 0xffffffffu;
    if (!(bits&0x7fffffffu)) bits=0;
    return (bits>>31) ? ~bits : bits^0x80000000u;
}

WM_INLINE float wm_sampling_score(uint rank) {
    return wm_float((rank>>31) ? rank^0x80000000u : ~rank);
}

#ifdef __CUDACC__
#define WM_PROB double
WM_INLINE uint wm_sampling_max(uint x) {
    for (int i=16;i;i/=2) x=max(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
__global__ void wm_sampling_top(wm_choice *out,const float *logits,const wm_choice *src,
                               uint *seen,wm_sampling p,uint initial) {
    uint row=blockIdx.x,lane=threadIdx.x;
#else
#define WM_PROB float
#define wm_sampling_max simd_max
kernel void wm_sampling_top(device wm_choice *out [[buffer(0)]],device const float *logits [[buffer(1)]],
                            device const wm_choice *src [[buffer(2)]],device uint *seen [[buffer(3)]],
                            constant wm_sampling &p [[buffer(4)]],constant uint &initial [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
#endif
    // Retaining each tile's best k is exact: a discarded candidate
    // already has k higher-ranked tokens in its own tile.
    wm_choice localBest[8];
    for (uint i=0;i<8;i++) {
        uint id=row*WM_SAMPLE_WIDTH+i*32+lane;
        wm_choice item={0,0xffffffffu};
        if (id<p.count) {
            if (initial) {
                float v=logits[id];
                if (p.cap!=0 && (wm_bits(v)&0x7fffffffu)<=0x7f800000u) {
                    // tanh rounds to +/-1 in float32 beyond this range.
                    // Avoid overflow in the fast Metal exponential.
                    float z=v*p.scale;
                    v=z>=10 ? p.cap : z<=-10 ? -p.cap : p.cap*float(tanh(WM_PROB(z)));
                }
                if (p.penalty!=0) {
                    uint used=id==p.previous || (!p.reset && seen[id]);
                    seen[id]=used;
                    if (used) v-=p.penalty;
                }
                if (!p.k) seen[p.count+id]=wm_bits(v);
                item.rank=wm_sampling_rank(v);
                item.id=id;
            } else item=src[id];
        }
        localBest[i]=item;
    }
    uint k=p.k ? p.k : 1;
    for (uint r=0;r<k;r++) {
        wm_choice best=localBest[0];
        uint winner=0;
        for (uint i=1;i<8;i++) {
            wm_choice item=localBest[i];
            if (item.rank>best.rank || (item.rank==best.rank && item.id<best.id)) {
                best=item;
                winner=i;
            }
        }
        uint rank=wm_sampling_max(best.rank);
        uint id=~wm_sampling_max(best.rank==rank ? ~best.id : 0u);
        if (!lane) {
            wm_choice item={rank,id};
            out[row*k+r]=item;
        }
        if (id==best.id) localBest[winner].rank=0;
    }
}

#ifdef __CUDACC__
__global__ void wm_sampling_mass(float *weights,const wm_choice *src,wm_sampling p) {
    uint row=blockIdx.x,lane=threadIdx.x;
#else
kernel void wm_sampling_mass(device float *weights [[buffer(0)]],device const wm_choice *src [[buffer(1)]],
                             constant wm_sampling &p [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
#endif
    if (!src[0].rank || src[0].rank==0xffffffffu) return;
    float high=wm_sampling_score(src[0].rank);
    WM_PROB minimum=p.minP>0 ? WM_PROB(p.temperature)*log(WM_PROB(p.minP)) : -WM_PROB(INFINITY);
    float total=0;
    for (uint i=0;i<WM_SAMPLE_WIDTH;i+=32) {
        uint id=row*WM_SAMPLE_WIDTH+i+lane;
        if (id<p.count) {
            float x=weights[id];
            float mass=WM_PROB(x)-high<minimum ? 0 : float(exp(WM_PROB(x-high)/p.temperature));
            weights[id]=mass;
            total+=mass;
        }
    }
    total=wm_sum(total);
    if (!lane) weights[p.count+row]=total;
}

#ifdef __CUDACC__
__global__ void wm_sampling_draw(float *out,const wm_choice *src,wm_sampling p,const float *weights) {
    if (threadIdx.x) return;
#else
kernel void wm_sampling_draw(device float *out [[buffer(0)]],device const wm_choice *src [[buffer(1)]],
                             constant wm_sampling &p [[buffer(2)]],device const float *weights [[buffer(3)]],
                             uint lane [[thread_index_in_threadgroup]]) {
    if (lane) return;
#endif
    if (!src[0].rank || src[0].rank==0xffffffffu) {out[0]=-1;return;}
    if (!p.k) {
        // Use the same uniform draw and vocabulary order as the host.
        // Only scan individual weights in the selected tile.
        uint tiles=(p.count+WM_SAMPLE_WIDTH-1)/WM_SAMPLE_WIDTH;
        WM_PROB total=0;
        uint lastTile=0;
        for (uint i=0;i<tiles;i++) {
            float sum=weights[p.count+i];
            total+=sum;
            if (sum>0) lastTile=i;
        }
        WM_PROB mark=(WM_PROB(p.uniform)+WM_PROB(p.remainder))*total;
        uint last=src[0].id;
        for (uint i=0;i<=lastTile;i++) {
            float sum=weights[p.count+i];
            if (sum<=0) continue;
            // A draw can round up to the total in single precision.
            if (mark>=sum && i<lastTile) {mark-=sum;continue;}
            for (uint j=i*WM_SAMPLE_WIDTH;j<min((i+1)*WM_SAMPLE_WIDTH,p.count);j++) {
                if (weights[j]>0) last=j;
                mark-=weights[j];
                if (mark<0) break;
            }
            break;
        }
        out[0]=float(last);
        return;
    }
    if (p.k==1) {out[0]=float(src[0].id);return;}
    // The shortlist is descending, with stable ascending token IDs on
    // ties. Apply min-p before the nucleus cutoff, as in the Go sampler.
    WM_PROB cdf[WM_SAMPLE_K], total=0;
    WM_PROB high=wm_sampling_score(src[0].rank);
    uint n=0;
    for (;n<p.k && src[n].rank;n++) {
        WM_PROB mass=exp((WM_PROB(wm_sampling_score(src[n].rank))-high)/WM_PROB(p.temperature));
        if (mass==0 || mass<p.minP) break;
        total+=mass;
        cdf[n]=total;
    }
    if (p.topP>0 && p.topP<1) {
        WM_PROB target=total*p.topP;
        for (uint i=0;i<n;i++) {
            if (cdf[i]>=target) {n=i+1;total=cdf[i];break;}
        }
    }
    WM_PROB mark=(WM_PROB(p.uniform)+WM_PROB(p.remainder))*total;
    uint i=0;
    while (i+1<n && cdf[i]<=mark) i++;
    out[0]=float(src[i].id);
}
#undef WM_PROB
#ifndef __CUDACC__
#undef wm_sampling_max
#endif
#endif
