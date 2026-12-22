kernel void wm_convolution_causal_8(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float4 *weights [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    uint2 coord [[thread_position_in_grid]]) {
    uint i=coord.x, start=coord.y*8;
    if (i>=p.width) return;
    if (p.stride==3) {
        wm_conv_strip<3>(out,x,weights[i],p,i,coord.y);
        return;
    }
    float4 taps=weights[i];
    device float *ring=out+p.state+i;
    float3 prev;
    for (uint j=0;j<3;j++) {
        uint lag=j+1;
        prev[j]=start ? x[(start-lag)*p.xStep+i] :
                p.position>=lag ? ring[((p.position-lag)%3)*p.width] : 0.0f;
    }
    for (uint t=start;t<min(start+8,p.batch);t++) {
        float raw=x[t*p.xStep+i];
        float v=raw*taps.w;
        v+=prev.x*taps.z;
        v+=prev.y*taps.y;
        v+=prev.z*taps.x;
        out[t*p.outStep+i]=wm_silu_f(v);
        prev=float3(raw,prev.xy);
    }
    if (!start) for (uint j=0;j<3;j++) {
        uint t=p.batch-1-j;
        ring[((p.position+t)%3)*p.width]=x[t*p.xStep+i];
    }
}
