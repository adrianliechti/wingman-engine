// The same query is used for all tokens. Load each bank channel once
// and keep it in registers until the per-depth coefficients are ready.
template<int Depth>
__global__ void wm_residual_inkling_depth_block(float *out,const float *bank,const float *query,wm_params p) {
    __shared__ float partial[Depth][8];
    uint t=p.first+blockIdx.x, tid=threadIdx.x;
    bank+=t*p.xStep;
    query+=p.headsPerKV*2304;
    out+=t*p.outStep;
    float values[Depth][9],weights[Depth]={};
    #pragma unroll
    for (int i=0;i<9;i++) {
        float q=query[tid+i*256];
        #pragma unroll
        for (int j=0;j<Depth;j++) {
            float a=bank[j*2304+tid+i*256];
            values[j][i]=a;
            weights[j]+=a*q;
        }
    }
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        float v=wm_sum(weights[j]);
        if (!(tid%32)) partial[j][tid/32]=v;
    }
    __syncthreads();
    float peak=-3.4028234e38f,den=0;
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        float v=tid%32<8 ? partial[j][tid%32] : 0.f;
        weights[j]=wm_sum(v)*(1.f/48.f);
        peak=fmaxf(peak,weights[j]);
    }
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        weights[j]=expf(weights[j]-peak);
        den+=weights[j];
    }
    #pragma unroll
    for (int i=0;i<9;i++) {
        float v=0;
        #pragma unroll
        for (int j=0;j<Depth;j++) v+=values[j][i]*(weights[j]/den);
        out[tid+i*256]=v;
    }
}
