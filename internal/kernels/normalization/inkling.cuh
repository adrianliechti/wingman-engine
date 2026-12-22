// A 2304-wide Inkling residual gives each of 256 threads nine channels.
// Use one block per token, preserving the same reduction for verification.
template<bool Maximum=false>
__device__ __forceinline__ float wm_ink_reduce(float value,float *shared) {
    const uint lane=threadIdx.x%32, warp=threadIdx.x/32;
    value=Maximum ? wm_max(value) : wm_sum(value);
    if (lane==0) shared[warp]=value;
    __syncthreads();
    value=lane<8 ? shared[lane] : (Maximum ? -3.4028234e38f : 0.f);
    return Maximum ? wm_max(value) : wm_sum(value);
}

template<int Mode>
__global__ void wm_normalization_inkling(float *out,const float *x,const float *y,wm_params p) {
    __shared__ float partial[8];
    const uint t=p.first+blockIdx.x, side=blockIdx.y;
    x=side ? y+t*p.yStep : x+t*p.xStep;
    out+=t*p.outStep+(Mode==RESIDUAL_INKLING_PUSH ? p.stride : side)*2304;
    float v[9],ss=0;
    #pragma unroll
    for (int i=0;i<9;i++) {
        float a=x[threadIdx.x+i*256];
        v[i]=a;
        ss+=a*a;
    }
    float gain=1.f/sqrtf(wm_ink_reduce(ss,partial)/2304.f+p.eps);
    #pragma unroll
    for (int i=0;i<9;i++) {
        uint j=threadIdx.x+i*256;
        out[j]=v[i]*gain*(Mode==NORMALIZATION_RMS ? y[j] : 1.f);
    }
}
