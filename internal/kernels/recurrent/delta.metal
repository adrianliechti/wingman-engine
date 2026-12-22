// A prompt SIMD group shares the query, key and gates across two
// state columns. Keep one column per group for short decode batches.
template<uint Columns>
inline void wm_delta_columns(device float *out, device const float *x, device const float *decay,
                             device const float *beta, constant wm_params &p, uint row, uint lane) {
    uint h=row/128, q=(h/p.headsPerKV)*32+lane;
    device float4 *state=reinterpret_cast<device float4 *>(out+p.state)+row*32+lane;
    float4 v[Columns];
    for (uint i=0;i<Columns;i++) v[i]=p.position==0 ? float4(0) : state[i*32];
    for (uint t=0;t<p.batch;t++) {
        device const float *input=x+t*p.xStep;
        device const float4 *in4=reinterpret_cast<device const float4 *>(input);
        float4 key=in4[p.stride/4+q], query=in4[q];
        float a=decay[t*p.yStep+h], b=wm_sigmoid(beta[t*p.wStep+h]);
        for (uint i=0;i<Columns;i++) {
            v[i]*=a;
            float delta=(input[2*p.stride+row+i]-simd_sum(dot(v[i],key)))*b;
            v[i]+=key*delta;
            if (p.undo && t+1<p.batch) state[i*32+(t+1)*p.undo/4]=v[i];
            float value=simd_sum(dot(v[i],query));
            if (!lane) out[t*p.outStep+row+i]=value*rsqrt(128.0f);
        }
    }
    for (uint i=0;i<Columns;i++) state[i*32]=v[i];
}

kernel void wm_recurrent_delta_128(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_delta_columns<1>(out,x,decay,beta,p,row,lane);
}

kernel void wm_recurrent_delta_pair(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint pair [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_delta_columns<2>(out,x,decay,beta,p,pair*2,lane);
}

// Mistral has 64 output columns per head and three updates per token.
// Two adjacent columns can reuse all three keys, gates and the query.
kernel void wm_recurrent_gdp_pair(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint pair [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_scan128<3,2>(out,x,decay,beta,p,pair/32,2*(pair%32),2*p.groups,lane);
}
