// Decode a dense BF16 row. Adjacent lanes load adjacent four-channel
// segments. Verification reuses each segment across the candidate block,
// with the same accumulation order as a single target token.
template<int Rows>
__global__ void wm_projection_inkling_mv(float *out,const float *x,const uint *w,wm_params p) {
    if (p.stride) wm_decode_params(p);
    uint row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    if (row>=p.groups) return;
    float sum[Rows]={};
    const uint2 *weights=reinterpret_cast<const uint2 *>(w)+row*(p.width/4);
    #pragma unroll 2
    for (uint j=lane;j<p.width/4;j+=32) {
        uint2 v=weights[j];
        float a=wm_float(v.x<<16),b=wm_float(v.x&0xffff0000);
        float c=wm_float(v.y<<16),d=wm_float(v.y&0xffff0000);
        #pragma unroll
        for (int t=0;t<Rows;t++) {
            if (Rows!=1 && t>=p.batch) break;
            float4 q=reinterpret_cast<const float4 *>(x+(p.first+t)*p.xStep)[j];
            sum[t]+=q.x*a;
            sum[t]+=q.y*b;
            sum[t]+=q.z*c;
            sum[t]+=q.w*d;
        }
    }
    #pragma unroll
    for (int t=0;t<Rows;t++) {
        if (Rows!=1 && t>=p.batch) break;
        uint pos=p.first+t;
        float v=wm_sum(sum[t]);
        if (!lane) out[pos*p.outStep+wm_slot(p.position+pos,p)*p.stride+row]=v;
    }
}

static void wm_launch_projection_inkling_mv(cudaStream_t stream,const wm_op &op,wm_params p) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x;
    const uint *w=(const uint *)op.weight;
    const dim3 threads(32,4);
    uint blocks=(p.groups+3)/4;
    if (p.batch==1)
        wm_projection_inkling_mv<1><<<blocks,threads,0,stream>>>(out,x,w,p);
    else if (p.batch==2)
        wm_projection_inkling_mv<2><<<blocks,threads,0,stream>>>(out,x,w,p);
    else if (p.batch<=4)
        wm_projection_inkling_mv<4><<<blocks,threads,0,stream>>>(out,x,w,p);
    else
        wm_projection_inkling_mv<8><<<blocks,threads,0,stream>>>(out,x,w,p);
}
