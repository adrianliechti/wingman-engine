#if defined(__CUDACC__) || defined(__METAL_VERSION__)
// Both scans have 128 key channels. Keep four FP32 lanes per output
// column in registers, sharing the same key and query across columns.
// The one-step Qwen scan shares Q/K heads and the three-step Mistral
// scan has separate keys, values and gates for each update.
template<int Steps,int Columns>
WM_INLINE void wm_scan128(WM_DEVICE float *out, WM_DEVICE const float *x,
                          WM_DEVICE const float *decays, WM_DEVICE const float *gates, wm_params p,
                          uint head, uint col, uint qdim, uint lane) {
    const uint dim=Steps==1 ? 128 : 64;
    const uint row=head*dim+col;
    const uint q=Steps==1 ? (head/p.headsPerKV)*128 : head*128;
    WM_DEVICE float *history=out+p.state+row*128+lane;
    float state[Columns][4];
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++)
            state[r][j]=p.position ? history[r*128+j*32] : 0.0f;
    // Expose the next token's independent loads while the current
    // column is reducing. The state updates still run in token order.
#ifdef __CUDACC__
    #pragma unroll 2
#endif
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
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
#ifdef __CUDACC__
            if (!lane) out[t*p.outStep+row+r]=v/sqrtf(128.f);
#else
            if (!lane) out[t*p.outStep+row+r]=v/sqrt(float(p.width));
#endif
        }
    }
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++) history[r*128+j*32]=state[r][j];
}
#endif

// One SIMD group advances one recurrent column across the whole chunk.
// The state fits in four floats per lane for Qwen4 (head dimension 128).
WM_KERNEL(wm_recurrent_delta) {
    uint h=row/p.width;
    uint q=(h/p.headsPerKV)*p.width, k=p.stride+q;
    WM_DEVICE float *history=out+p.state+row*p.width;
    float state[256/WM_LANES];
    for (uint i=lane;i<p.width;i+=WM_LANES)
        state[i/WM_LANES]=p.position==0 ? 0.0f : history[i];
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
        float decay=y[t*p.yStep+h], memory=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) {
            state[i/WM_LANES]*=decay;
            memory+=state[i/WM_LANES]*input[k+i];
        }
        float beta=wm_sigmoid(wm_float(w[t*p.wStep+h]));
        float delta=(input[2*p.stride+row]-wm_sum(memory))*beta;
        float value=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) {
            state[i/WM_LANES]+=delta*input[k+i];
            if (p.undo && t+1<p.batch) history[(t+1)*p.undo+i]=state[i/WM_LANES];
            value+=state[i/WM_LANES]*input[q+i];
        }
        value=wm_sum(value);
        if (lane==0) out[t*p.outStep+row]=value/sqrt(float(p.width));
    }
    for (uint i=lane;i<p.width;i+=WM_LANES) history[i]=state[i/WM_LANES];
}
