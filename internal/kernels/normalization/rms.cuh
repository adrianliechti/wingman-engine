// Use the same lane order for a staged row as for a single-warp RMS norm.
template<int Width>
__device__ __forceinline__ void wm_cuda_row_scale(const float *values,float &inv,float eps) {
    uint tid=threadIdx.x;
    __syncthreads();
    if (tid<32) {
        float ss=0;
        #pragma unroll 8
        for (uint j=0;j<Width;j+=32) {
            float v=values[j+tid];
            ss+=v*v;
        }
        ss=wm_sum(ss);
        if (!tid) inv=1.0f/sqrtf(ss/float(Width)+eps);
    }
    __syncthreads();
}

// Large residual vectors otherwise leave a single warp serially issuing
// hundreds of global loads. Stage each row with the whole block.
template<int Width>
__global__ void wm_normalization_rms_wide(float *out,const float *x,const float *gain,wm_params p) {
    __shared__ float values[Width], inv;
    uint tid=threadIdx.x, token=p.first+blockIdx.x;
    x+=token*p.xStep; out+=token*p.outStep;
    #pragma unroll
    for (uint i=tid;i<Width;i+=256) values[i]=x[i];
    wm_cuda_row_scale<Width>(values,inv,p.eps);
    #pragma unroll
    for (uint i=tid;i<Width;i+=256)
        out[i]=values[i]*inv*(p.headsPerKV==1 ? 1.0f : p.headsPerKV==2 ? gain[i] : 1.0f+gain[i]);
}
