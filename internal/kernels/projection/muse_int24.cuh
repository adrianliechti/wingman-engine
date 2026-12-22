// Muse fractional INT4 for one through sixteen tokens. Quantize each group
// of 256 activations to signed 24-bit fixed point. Three INT8 tensor-core
// products (signed high byte, unsigned middle and low bytes) reconstruct
// the dot product in FP32. Keep the checkpoint's packed codes and FP16
// scale and offset unchanged.
struct alignas(128) wm_s24_block {
    uint4 frag[8][32];
    uint2 last[8][32];
    float2 meta[8];
};
__global__ void wm_projection_pack_int24(wm_s24_block *dst,const float *x,wm_params p) {
#if __CUDA_ARCH__ >= 800
    uint t=blockIdx.y*8+threadIdx.y, lane=threadIdx.x, g=blockIdx.x;
    uint idx=(p.first+(t<p.batch?t:0))*p.xStep+g*256+lane*8;
    const float4 *src=reinterpret_cast<const float4 *>(x+idx);
    float4 a=src[0],b=src[1];
    float v[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float peak=0.f;
    #pragma unroll
    for (int i=0;i<8;i++) peak=fmaxf(peak,fabsf(v[i]));
    peak=wm_max(peak);
    // 256 * (2^23 - 1) still fits a signed 32-bit group sum.
    float scale=peak*(1.f/8388607.f);
    float inv=peak>0.f?8388607.f/peak:0.f;
    int sum=0;
    uint codes[6]={};
    #pragma unroll
    for (int i=0;i<8;i++) {
        int q=max(-8388607,min(8388607,__float2int_rn(v[i]*inv)));
        sum+=q;
        codes[i%2]|=((uint(q)>>16)&255u)<<(8*(i/2));
        codes[2+i%2]|=((uint(q)>>8)&255u)<<(8*(i/2));
        codes[4+i%2]|=(uint(q)&255u)<<(8*(i/2));
    }
    auto &bl=dst[blockIdx.y*(p.width/256)+g];
    // Each k32 fragment pairs four even and four odd activation bytes
    // with the low and high weight nibbles of the same four bytes.
    uint l=(lane%16)/4, z=(lane/16)*4+lane%4;
    bl.frag[z][threadIdx.y*4+l]=make_uint4(codes[0],codes[1],codes[2],codes[3]);
    bl.last[z][threadIdx.y*4+l]=make_uint2(codes[4],codes[5]);
    sum=__reduce_add_sync(0xffffffffu,sum);
    if (!lane) bl.meta[threadIdx.y]=make_float2(scale,float(sum));
#endif
}

template<bool High>
static __device__ __forceinline__ void wm_24_product(int (&acc)[4],uint a,uint b,uint c,uint d) {
#if __CUDA_ARCH__ >= 800
    uint a0=a&0x0f0f0f0fu, a1=b&0x0f0f0f0fu;
    uint a2=(a>>4)&0x0f0f0f0fu, a3=(b>>4)&0x0f0f0f0fu;
    if constexpr (High)
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
           : "+r"(acc[0]),"+r"(acc[1]),"+r"(acc[2]),"+r"(acc[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(c),"r"(d));
    else
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
           : "+r"(acc[0]),"+r"(acc[1]),"+r"(acc[2]),"+r"(acc[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(c),"r"(d));
#endif
}

template<int Parts>
__global__ void wm_projection_muse_int24(float *out,const wm_s24_block *input,const uint *w,wm_params p) {
#if __CUDA_ARCH__ >= 800
    constexpr int Warps=8;
    uint lane=threadIdx.x,l=lane%4,row=blockIdx.x*16+lane/4;
    uint nw=p.width/8, groups=p.width/256;
    float totals[Parts][4]={};
    for(uint g=threadIdx.y;g<groups;g+=Warps) {
        int high[Parts][4]={},middle[Parts][4]={},low[Parts][4]={};
        #pragma unroll
        for (int s=0;s<2;s++) {
            uint at=row*nw+g*32+s*16+l*4;
            uint4 a=*reinterpret_cast<const uint4 *>(w+at);
            uint4 b=*reinterpret_cast<const uint4 *>(w+at+8*nw);
            #pragma unroll
            for (int z=0;z<4;z++) {
                uint u=reinterpret_cast<uint *>(&a)[z],v=reinterpret_cast<uint *>(&b)[z];
                #pragma unroll
                for (int i=0;i<Parts;i++) {
                    uint4 val=input[i*groups+g].frag[s*4+z][lane];
                    wm_24_product<true>(high[i],u,v,val.x,val.y);
                    wm_24_product<false>(middle[i],u,v,val.z,val.w);
                    uint2 ls=input[i*groups+g].last[s*4+z][lane];
                    wm_24_product<false>(low[i],u,v,ls.x,ls.y);
                }
            }
        }
        uint m=p.elements/8+row*groups+g;
        float2 affine[2]={make_float2(wm_half(w[m]),wm_half(w[m]>>16)),
                          make_float2(wm_half(w[m+8*groups]),wm_half(w[m+8*groups]>>16))};
        #pragma unroll
        for (int i=0;i<Parts;i++) {
            #pragma unroll
            for (int j=0;j<4;j++) {
                float2 xs=input[i*groups+g].meta[l*2+j%2],ws=affine[j/2];
                float q=float(high[i][j]*256+middle[i][j])*256.f+float(low[i][j]);
                totals[i][j]+=(q+xs.y*ws.y)*(xs.x*ws.x);
            }
        }
    }
    __shared__ float scratch[Warps][Parts][4][32];
    #pragma unroll
    for (int i=0;i<Parts;i++)
        #pragma unroll
        for (int j=0;j<4;j++) scratch[threadIdx.y][i][j][lane]=totals[i][j];
    __syncthreads();
    if (threadIdx.y==0) {
        #pragma unroll
        for (int i=0;i<Parts;i++)
            #pragma unroll
            for (int j=0;j<4;j++) {
                float val=totals[i][j];
                #pragma unroll
                for (int k=1;k<Warps;k++) val+=scratch[k][i][j][lane];
                uint t=i*8+l*2+j%2;
                if (t<p.batch) out[t*p.outStep+row+8*(j/2)]=val;
            }
    }
#endif
}

static void wm_launch_projection_muse_int24(cudaStream_t stream,const wm_op &op,wm_params p,wm_s24_block *buf) {
    const float *x=(const float *)op.x;
    const uint *w=(const uint *)op.weight;
    float *out=(float *)op.out;
    wm_projection_pack_int24<<<dim3(p.width/256,(p.batch+7)/8),dim3(32,8),0,stream>>>(buf,x,p);
    if (p.batch<=8) wm_projection_muse_int24<1><<<p.groups/16,dim3(32,8),0,stream>>>(out,buf,w,p);
    else wm_projection_muse_int24<2><<<p.groups/16,dim3(32,8),0,stream>>>(out,buf,w,p);
}
