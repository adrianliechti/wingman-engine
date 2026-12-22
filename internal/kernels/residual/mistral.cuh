// A Mistral reader takes three residual streams into one RMS norm.
// It can immediately follow the writer of those same three streams.
static inline int wm_mistral_residual(const wm_op *op, int remaining) {
    int write = op->kind == RESIDUAL_MISTRAL_WRITE;
    if (remaining < 2+write || op->output || op->minPosition) return 0;
    const wm_op *read = op+write, *norm = read+1;
    if (read->kind != RESIDUAL_MISTRAL_READ || norm->kind != NORMALIZATION_RMS || read->output || norm->output ||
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
__global__ void wm_residual_mistral_norm(float *residual, const float *x, const float *write, const float *retain,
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
