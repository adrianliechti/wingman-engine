// The next hyper-connection normally starts with a normalization of the
// updated residual. Keep each 2048-channel stream in one warp so its
// reduction order stays unchanged and the residual is read just once.
template<bool Gate=false>
__global__ void wm_residual_streams_inject_rms(float *residual,const float *x,const float *gates,
                                   float *normed,const float *gain,wm_params p,
                                   const uint *weights=nullptr,float *next=nullptr) {
    __shared__ float input[Gate ? 8192 : 1];
    uint t=blockIdx.x, stream=threadIdx.y, lane=threadIdx.x;
    float gate=2.f*wm_sigmoid(gates[t*p.yStep+stream]/4.f);
    float values[64], ss=0;
    uint base=t*p.outStep+stream*2048+lane;
    #pragma unroll
    for (uint j=0;j<64;j++) {
        float v=residual[base+32*j]+gate*x[t*p.xStep+lane+32*j];
        residual[base+32*j]=v;
        values[j]=v;
        ss+=v*v;
    }
    float scale=1.f/sqrtf(wm_sum(ss)/2048.f+p.eps);
    #pragma unroll
    for (uint j=0;j<64;j++) {
        uint i=stream*2048+lane+32*j;
        float v=values[j]*scale*(1.f+gain[i]);
        normed[base+32*j]=v;
        if (Gate) input[i]=v;
    }
    if (Gate) {
        // Each warp now projects all four streams into one gate. The
        // barrier also protects the old gate values until their last read.
        __syncthreads();
        float value=wm_gate_sum<64>(input,weights+stream*4096,lane);
        if (!lane) next[t*p.yStep+stream]=value;
    }
}

// A single token would leave only four warps running. Split each stream
// across a block for the loads and stores, keeping the sum in exactly the
// same order as the prompt kernel.
__global__ void wm_residual_streams_inject_decode(float *residual,const float *x,const float *gates,
                                      float *normed,const float *gain,wm_params p) {
    __shared__ float values[2048], scale;
    uint t=blockIdx.x, stream=blockIdx.y, tid=threadIdx.x;
    uint base=t*p.outStep+stream*2048;
    float gate=2.f*wm_sigmoid(gates[t*p.yStep+stream]/4.f);
    #pragma unroll
    for (uint i=tid;i<2048;i+=256) {
        float v=residual[base+i]+gate*x[t*p.xStep+i];
        residual[base+i]=values[i]=v;
    }
    __syncthreads();
    if (tid<32) {
        float ss=0;
        #pragma unroll
        for (uint j=0;j<2048;j+=32) {
            float v=values[tid+j];
            ss+=v*v;
        }
        ss=wm_sum(ss);
        if (!tid) scale=1.f/sqrtf(ss/2048.f+p.eps);
    }
    __syncthreads();
    #pragma unroll
    for (uint i=tid;i<2048;i+=256)
        normed[base+i]=values[i]*scale*(1.f+gain[stream*2048+i]);
}
