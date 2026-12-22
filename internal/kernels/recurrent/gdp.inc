WM_KERNEL(wm_recurrent_gdp_qkv) {
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) out[i]=x[i];
    for (uint i=lane;i<p.stride;i+=WM_ROW_THREADS) out[p.width+i]=y[i];
    for (uint i=lane;i<p.headsPerKV;i+=WM_ROW_THREADS) out[p.width+p.stride+i]=wm_float(w[i]);
}

// One warp owns one output channel. Decay once per token, then apply
// the three ordered rank-one updates before contracting with the query.
WM_KERNEL(wm_recurrent_gdp) {
    uint h=row/p.stride, steps=p.headsPerKV, heads=p.groups/p.stride;
    uint qdim=heads*p.width;
    WM_DEVICE float *memory=out+p.state+row*p.width;
    float state[128/WM_LANES];
    for (uint i=lane;i<p.width;i+=WM_LANES)
        state[i/WM_LANES]=p.position ? memory[i] : 0.0f;
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
        float decay=y[t*p.yStep+h];
        for (uint i=lane;i<p.width;i+=WM_LANES) state[i/WM_LANES]*=decay;
        for (uint u=0;u<steps;u++) {
            uint part=h*steps+u, k=qdim+part*p.width;
            float target=input[qdim*(steps+1)+part*p.stride+row%p.stride];
            float beta=wm_sigmoid(wm_float(w[t*p.wStep+part]));
            float pred=0;
            for (uint i=lane;i<p.width;i+=WM_LANES) pred+=state[i/WM_LANES]*input[k+i];
            float delta=(target-wm_sum(pred))*beta;
            for (uint i=lane;i<p.width;i+=WM_LANES) state[i/WM_LANES]+=input[k+i]*delta;
        }
        if (p.undo && !t) {
            for (uint i=lane;i<p.width;i+=WM_LANES) memory[p.undo+i]=state[i/WM_LANES];
        }
        float v=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) v+=state[i/WM_LANES]*input[h*p.width+i];
        v=wm_sum(v);
        if (!lane) out[t*p.outStep+row]=v/sqrt(float(p.width));
    }
    for (uint i=lane;i<p.width;i+=WM_LANES) memory[i]=state[i/WM_LANES];
}
