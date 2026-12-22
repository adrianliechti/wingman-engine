// Only the first three rows can read the preceding batch. One thread
// owns those rows and the ring update for a channel. Later rows use the
// contiguous input and can all start independently.
__global__ void wm_convolution_inkling_strip(float *out,const float *x,const float *taps,const float *dynamic,wm_params p) {
    uint i=blockIdx.x*128+threadIdx.x;
    if (i>=p.width) return;
    float *ring=out+p.state;
    uint first=blockIdx.y ? blockIdx.y+2 : 0;
    uint end=blockIdx.y ? first+1 : 3;
    for (uint t=first;t<end;t++) {
        float v=x[t*p.xStep+i];
        #pragma unroll
        for (uint lag=0;lag<4;lag++) {
            if (p.position+t<lag) continue;
            float value=lag<=t ? x[(t-lag)*p.xStep+i] : ring[(p.position+t-lag)%3*p.width+i];
            float k=p.stride ? taps[lag*p.width+i]+dynamic[t*p.wStep+(i/p.stride)*4+lag] : taps[i*4+3-lag];
            v+=value*k;
        }
        out[t*p.outStep+i]=v*(p.stride ? 1.f/3.f : 0.4472135954999579f);
    }
    if (!blockIdx.y) {
        for (uint t=p.batch-3;t<p.batch;t++)
            ring[(p.position+t)%3*p.width+i]=x[t*p.xStep+i];
    }
}
