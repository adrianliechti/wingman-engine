// Short prompts and verification touch a handful of routed rows per
// expert. Convert each packed pair directly on SM12x and retain the
// FP32 activation and reduction order of the portable decoder.
#ifdef WM_SM12_FP4
template<bool NV>
__device__ __forceinline__ float wm_ink_dot(const uint *w,const float *x,uint row,uint expert,wm_params p) {
    const uint pitch=p.width/(NV ? 8 : 4);
    const uint *scales=w+p.elements/(NV ? 8 : 4);
    const float outer=NV ? wm_float(scales[p.elements/64+1+expert]) : 1.f;
    float acc=0;
    #pragma unroll 2
    for (uint j=threadIdx.x;j<pitch;j+=32) {
        uint k=row*pitch+j,code=w[k];
        if (NV) {
            float scale=outer*wm_e4m3(reinterpret_cast<const unsigned char *>(scales)[k/2]);
            #pragma unroll
            for (int i=0;i<4;i++) {
                __half2 pair=__nv_cvt_fp4x2_to_halfraw2(code>>(8*i),__NV_E2M1);
                float2 w2=__half22float2(pair);
                float2 v=reinterpret_cast<const float2 *>(x)[j*4+i];
                acc+=v.x*(w2.x*scale);
                acc+=v.y*(w2.y*scale);
            }
        } else {
            uint e=reinterpret_cast<const unsigned char *>(scales)[k/8];
            float scale=e ? wm_float(e<<23) : 0x1p-127f;
            float part=0;
            #pragma unroll
            for (int i=0;i<2;i++) {
                __half2 pair=__nv_cvt_fp8x2_to_halfraw2(code>>(16*i),__NV_E4M3);
                float2 w2=__half22float2(pair);
                float2 v=reinterpret_cast<const float2 *>(x)[j*2+i];
                part+=v.x*w2.x;
                part+=v.y*w2.y;
            }
            acc+=part*scale;
        }
    }
    return acc;
}

template<bool NV,bool Up>
__global__ void wm_experts_inkling_direct(float *out,const float *x,const float *routes,const uint *w,wm_params p) {
    const uint t=blockIdx.y, row=blockIdx.x*4+threadIdx.y;
    if (row>=p.groups) return;
    x+=t*p.xStep;
    routes+=t*p.yStep;
    float v=0;
    if (Up) {
        const uint expert=uint(routes[2*(row/p.stride)]);
        uint r=2*(expert*p.stride+row%p.stride);
        float g=wm_sum(wm_ink_dot<NV>(w,x,r,expert,p));
        float u=wm_sum(wm_ink_dot<NV>(w,x,r+1,expert,p));
        if (!threadIdx.x) v=wm_ink_gate(g,u);
    } else {
        for (uint i=0;i<p.headsPerKV;i++) {
            const uint expert=uint(routes[2*i]);
            v+=wm_ink_dot<NV>(w,x+i*p.width,expert*p.stride+row,expert,p)*routes[2*i+1];
        }
        v=wm_sum(v);
    }
    if (!threadIdx.x) out[t*p.outStep+row]=v;
}

template<bool NV>
static void wm_launch_experts_inkling_project(cudaStream_t stream,const wm_op &op,wm_params p) {
    dim3 grid((p.groups+3)/4,p.batch),block(32,4);
    auto out=(float *)op.out;
    auto x=(const float *)op.x, routes=(const float *)op.y;
    auto w=(const uint *)op.weight;
    if (op.kind==EXPERTS_PROJECT_IN)
        wm_experts_inkling_direct<NV,true><<<grid,block,0,stream>>>(out,x,routes,w,p);
    else
        wm_experts_inkling_direct<NV,false><<<grid,block,0,stream>>>(out,x,routes,w,p);
}
#endif
