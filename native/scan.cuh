// Input and output are separate arrays. Only tile zero needs the old
// history, so it can also commit the final ring entries without a barrier.
// Every other tile reads its three preceding rows directly from x.
template<int Chunk>
__global__ void wm_cuda_conv(float *out,const float *x,const float *weights,wm_params p) {
    const uint i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=p.width) return;
    const float4 taps=reinterpret_cast<const float4 *>(weights)[i];
    float *ring=out+p.state+i;
    uint start=blockIdx.y*Chunk;
    float prev[3];
    #pragma unroll
    for (uint j=0;j<3;j++) {
        uint lag=j+1;
        prev[j]=start ? x[(start-lag)*p.xStep+i] : p.position>=lag ?
            ring[((p.position-lag)%3)*p.width] : 0.0f;
    }
    #pragma unroll
    for (uint j=0;j<Chunk;j++) {
        const uint t=start+j;
        if (t>=p.batch) break;
        float raw=x[t*p.xStep+i];
        float v=__fmul_rn(raw,taps.w);
        v=fmaf(prev[0],taps.z,v);
        v=fmaf(prev[1],taps.y,v);
        v=fmaf(prev[2],taps.x,v);
        out[t*p.outStep+i]=wm_silu_f(v);
        prev[2]=prev[1]; prev[1]=prev[0]; prev[0]=raw;
    }
    if (!start) {
        #pragma unroll
        for (uint j=0;j<3;j++) {
            if (p.batch>j) {
                uint t=p.batch-1-j;
                ring[((p.position+t)%3)*p.width]=x[t*p.xStep+i];
            }
        }
    }
}

// Both scans have 128 key channels. Keep four FP32 lanes per output
// column in registers, sharing the same key and query across columns.
// The one-step Qwen scan shares Q/K heads and the three-step Mistral
// scan has separate keys, values and gates for each update.
template<int Steps,int Columns>
__global__ void wm_cuda_scan(float *out,const float *x,const float *decays,
                             const float *gates,wm_params p) {
    const uint lane=threadIdx.x, head=blockIdx.y;
    const uint dim=Steps==1 ? 128 : p.stride;
    const uint col=(blockIdx.x*blockDim.y+threadIdx.y)*Columns;
    const uint row=head*dim+col;
    if (col>=dim) return;
    const uint q=Steps==1 ? (head/p.headsPerKV)*128 : head*128;
    const uint qdim=Steps==1 ? p.stride : gridDim.y*128;
    float *history=out+p.state+row*128+lane;
    float state[Columns][4];
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++)
            state[r][j]=p.position ? history[r*128+j*32] : 0.0f;
    #pragma unroll 1
    for (uint t=0;t<p.batch;t++) {
        const float *input=x+t*p.xStep;
        float decay=decays[t*p.yStep+head];
        #pragma unroll
        for (int u=0;u<Steps;u++) {
            uint part=head*Steps+u;
            uint key=qdim+(Steps==1 ? q : part*128);
            uint target=qdim*(Steps+1)+part*dim+col;
            float beta=wm_sigmoid(gates[t*p.wStep+part]);
            float k[4];
            #pragma unroll
            for (int j=0;j<4;j++) k[j]=input[key+lane+j*32];
            #pragma unroll
            for (int r=0;r<Columns;r++) {
                float pred=0;
                #pragma unroll
                for (int j=0;j<4;j++) {
                    if (!u) state[r][j]*=decay;
                    pred+=state[r][j]*k[j];
                }
                float delta=(input[target+r]-wm_sum(pred))*beta;
                #pragma unroll
                for (int j=0;j<4;j++) state[r][j]+=delta*k[j];
            }
        }
        #pragma unroll
        for (int r=0;r<Columns;r++) {
            float v=0;
            #pragma unroll
            for (int j=0;j<4;j++) v+=state[r][j]*input[q+lane+j*32];
            v=wm_sum(v);
            if (!lane) out[t*p.outStep+row+r]=v/sqrtf(128.f);
        }
    }
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++) history[r*128+j*32]=state[r][j];
}

// Large residual vectors otherwise leave a single warp serially issuing
// hundreds of global loads. Stage each row with the whole block, but keep
// the existing lane order when computing the sum of squares.
template<int Width>
__global__ void wm_cuda_rms(float *out,const float *x,const float *gain,wm_params p) {
    __shared__ float values[Width], inv;
    uint tid=threadIdx.x, token=p.first+blockIdx.x;
    x+=token*p.xStep; out+=token*p.outStep;
    #pragma unroll
    for (uint i=tid;i<Width;i+=256) values[i]=x[i];
    __syncthreads();
    if (tid<32) {
        float ss=0;
        #pragma unroll 8
        for (uint j=0;j<Width;j+=32) {
            float v=values[j+tid];
            ss+=v*v;
        }
        ss=wm_sum(ss);
        if (!tid) inv=1.0f/sqrtf(ss/float(Width)+p.eps);
    }
    __syncthreads();
    #pragma unroll
    for (uint i=tid;i<Width;i+=256)
        out[i]=values[i]*inv*(p.headsPerKV==1 ? 1.0f : p.headsPerKV==2 ? gain[i] : 1.0f+gain[i]);
}

// The next hyper-connection normally starts with a normalization of the
// updated residual. Keep each 2048-channel stream in one warp so its
// reduction order stays unchanged and the residual is read just once.
__global__ void wm_cuda_inject_rms(float *residual,const float *x,const float *gates,
                                   float *normed,const float *gain,wm_params p) {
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
    for (uint j=0;j<64;j++)
        normed[base+32*j]=values[j]*scale*(1.f+gain[stream*2048+lane+32*j]);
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
