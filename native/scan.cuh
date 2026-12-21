template<uint Stride>
__global__ void wm_cuda_conv(float *out,const float *x,const float *weights,wm_params p) {
    uint i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=p.width) return;
    wm_conv_strip<Stride>(out,x,reinterpret_cast<const float4 *>(weights)[i],p,i,blockIdx.y);
}

template<int Steps,int Columns>
__global__ void wm_cuda_scan(float *__restrict__ out,const float *__restrict__ x,
                             const float *__restrict__ decays,const float *__restrict__ gates,wm_params p) {
    const uint lane=threadIdx.x, head=blockIdx.y;
    const uint dim=Steps==1 ? 128 : p.stride;
    const uint col=(blockIdx.x*blockDim.y+threadIdx.y)*Columns;
    if (col>=dim) return;
    uint qdim=Steps==1 ? p.stride : gridDim.y*128;
    wm_scan128<Steps,Columns>(out,x,decays,gates,p,head,col,qdim,lane);
}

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
__global__ void wm_cuda_rms(float *out,const float *x,const float *gain,wm_params p) {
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

// A Mistral reader takes three residual streams into one RMS norm.
// It can immediately follow the writer of those same three streams.
static inline int wm_mistral_residual(const wm_op *op, int remaining) {
    int write = op->kind == M_WRITE;
    if (remaining < 2+write || op->output || op->minPosition) return 0;
    const wm_op *read = op+write, *norm = read+1;
    if (read->kind != M_READ || norm->kind != Q_RMS || read->output || norm->output ||
        read->minPosition || norm->minPosition ||
        read->groups != 1 || read->params.stride != 3 || read->params.width != 3072 ||
        read->params.xStep != 9216 || read->params.outStep != 3072 || read->params.yStep ||
        norm->groups != 1 || norm->params.width != 3072 || norm->params.headsPerKV != 2 ||
        norm->params.xStep != 3072 || norm->params.outStep != 3072 || norm->params.yStep ||
        norm->x != read->out || norm->out != read->out || read->out == read->x) return 0;
    if (write && (op->groups != 3 || op->params.width != 3072 || op->out != read->x || op->out == op->x ||
                  op->params.xStep != 3072 || op->params.outStep != 9216 ||
                  op->params.yStep || op->params.wStep)) return 0;
    return 2+write;
}

// Stage the reader result in the reduction buffer. Updating the streams
// here lets this block reuse those values before they leave registers.
template<bool Write>
__global__ void wm_mistral_residual_norm(float *residual, const float *x, const float *write, const float *retain,
                                         const float *read, float *out, const float *gain, float eps) {
    __shared__ float data[3072], inv;
    uint t=blockIdx.x, tid=threadIdx.x;
    float a[3],b[3],c[3];
    #pragma unroll
    for (uint j=0;j<3;j++) {
        if (Write) {
            a[j]=1.f-0.1f*wm_sigmoid(-retain[j]);
            b[j]=2.f*wm_sigmoid(write[j]);
        }
        c[j]=wm_sigmoid(read[j]);
    }
    #pragma unroll
    for (uint i=tid;i<3072;i+=256) {
        float v=0;
        #pragma unroll
        for (uint j=0;j<3;j++) {
            uint k=(3*t+j)*3072+i;
            float r=residual[k];
            if (Write) residual[k]=r=a[j]*r+b[j]*x[t*3072+i];
            v+=r*c[j];
        }
        data[i]=v;
    }
    wm_cuda_row_scale<3072>(data,inv,eps);
    #pragma unroll
    for (uint i=tid;i<3072;i+=256) out[t*3072+i]=data[i]*inv*gain[i];
}

// The next hyper-connection normally starts with a normalization of the
// updated residual. Keep each 2048-channel stream in one warp so its
// reduction order stays unchanged and the residual is read just once.
template<bool Gate=false>
__global__ void wm_cuda_inject_rms(float *residual,const float *x,const float *gates,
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
__global__ void wm_cuda_inject_decode(float *residual,const float *x,const float *gates,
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
