// The relative projection has 16 channels. For the nearest 1024
// positions, read it with adjacent lanes addressing adjacent lags.
__global__ void wm_attention_inkling_softmax_warp(float *scores,const float *x,const float *sink,const float *rel,wm_params p) {
    wm_decode_params(p);
    __shared__ float peaks[8],sums[8];
    uint h=blockIdx.x,t=blockIdx.y;
    p.position+=t;
    uint n=wm_visible(p);
    scores+=t*p.outStep+h*n;
    x+=t*p.xStep+h*16;
    float extra=sink[t*p.yStep+h];
    float peak=extra;
    for (uint i=threadIdx.x;i<n;i+=256) {
        uint lag=n-1-i;
        float bias=0;
        if (lag<p.stride) {
            #pragma unroll
            for (int j=0;j<16;j++) bias+=x[j]*rel[j*p.stride+lag];
        }
        float v=scores[i]+bias;
        scores[i]=v;
        peak=fmaxf(peak,v);
    }
    peak=wm_ink_reduce<true>(peak,peaks);
    float total=0;
    for (uint i=threadIdx.x;i<n;i+=256) {
        float v=expf(scores[i]-peak);
        scores[i]=v;
        total+=v;
    }
    total=wm_ink_reduce(total,sums)+expf(extra-peak);
    for (uint i=threadIdx.x;i<n;i+=256) scores[i]/=total;
}
