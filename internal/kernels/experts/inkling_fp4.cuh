// Native Inkling expert activations on Blackwell. The input scales in
// this checkpoint are dynamic. Muse's calibrated tensor scales cannot
// be reused. Both projections round the expert input to BF16 first.
#ifdef WM_SM12_FP4
__device__ __forceinline__ float wm_ink_bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float4 wm_ink_bf4(float4 x) {
    return make_float4(wm_ink_bf(x.x),wm_ink_bf(x.y),wm_ink_bf(x.z),wm_ink_bf(x.w));
}

__device__ __forceinline__ float wm_ink_max4(float4 x) {
    return fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
}

struct wm_ink_candidate {
    unsigned short codes;
    unsigned char scale;
    float error;
};

// Evaluate a single block scale on four adjacent values per lane.
// Horizontally sum the absolute error over all 16 values.
__device__ __forceinline__ wm_ink_candidate wm_ink_trial(float4 v,float outer,float inverse,float peak,uint mask) {
    __nv_fp8_e4m3 code(peak);
    float sf=float(code);
    float divisor=sf==0.f ? 0.f : 1.f/(sf*inverse);
    __nv_fp4x4_e2m1 q(make_float4(v.x*divisor,v.y*divisor,v.z*divisor,v.w*divisor));
    __half2 a=__nv_cvt_fp4x2_to_halfraw2(q.__x,__NV_E2M1);
    __half2 b=__nv_cvt_fp4x2_to_halfraw2(q.__x>>8,__NV_E2M1);
    float2 lo=__half22float2(a),hi=__half22float2(b);
    float e0=fabsf(__fmul_rn(lo.x*sf,outer)-v.x)+fabsf(__fmul_rn(lo.y*sf,outer)-v.y);
    float e1=fabsf(__fmul_rn(hi.x*sf,outer)-v.z)+fabsf(__fmul_rn(hi.y*sf,outer)-v.w);
    float error=e0+e1;
    error+=__shfl_xor_sync(mask,error,1,4);
    error+=__shfl_xor_sync(mask,error,2,4);
    return {q.__x,code.__x,error};
}

// Packed layout is codes, block scales, then the NVFP4 per-row scale.
template<bool NV>
__global__ void wm_experts_inkling_pack(uint *out,const float *x,uint width,uint pitch,uint rows) {
    uint row=blockIdx.x,tid=threadIdx.x;
    const float4 *src=reinterpret_cast<const float4 *>(x+row*pitch);
    auto sf=reinterpret_cast<unsigned char *>(out+rows*width/(NV ? 8 : 4));
    float outer=1.f,enc=1.f,inv=1.f;
    if (NV) {
        __shared__ float peaks[8];
        float largest=0.f;
        for (uint i=tid;i<width/4;i+=256)
            largest=fmaxf(largest,wm_ink_max4(wm_ink_bf4(src[i])));
        largest=wm_ink_reduce<true>(largest,peaks);
        outer=largest*(1.f/1536.f);
        enc=largest>0.f ? 1536.f/largest : 0.f;
        inv=enc>0.f ? 1.f/enc : 0.f;
        if (!tid) reinterpret_cast<float *>(sf+rows*width/16)[row]=outer;
    }
    for (uint i=tid;i<width/4;i+=256) {
        uint mask=__activemask(),index=row*(width/4)+i;
        float4 v=wm_ink_bf4(src[i]);
        float peak=wm_ink_max4(v);
        peak=fmaxf(peak,__shfl_xor_sync(mask,peak,1,8));
        peak=fmaxf(peak,__shfl_xor_sync(mask,peak,2,8));
        if (NV) {
            // fouroversix_mae. Prefer the six-level scale on ties.
            wm_ink_candidate a=wm_ink_trial(v,outer,inv,peak*(enc*(1.f/6.f)),mask);
            wm_ink_candidate b=wm_ink_trial(v,outer,inv,peak*(enc*0.25f),mask);
            wm_ink_candidate best=b.error<a.error ? b : a;
            reinterpret_cast<unsigned short *>(out)[index]=best.codes;
            if (!(i%4)) sf[index/4]=best.scale;
        } else {
            // MXFP8 uses the smallest power of two spanning 32 values.
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,4,8));
            float raw=peak*(1.f/448.f);
            uint exponent=raw<=0x1p-127f ? 0 : min(254u,(__float_as_uint(raw)+0x7fffffu)>>23);
            float r=exponent ? 1.f/wm_float(exponent<<23) : 0x1p127f;
            __nv_fp8x4_e4m3 codes(make_float4(v.x*r,v.y*r,v.z*r,v.w*r));
            out[index]=codes.__x;
            if (!(i%8)) sf[index/8]=(unsigned char)exponent;
        }
    }
}

// Up to four 8-token fragments use the same expert rows. For short
// batches there is one slot per warp tile, avoiding the routing scan.
// In the input projection the two halves of A are the interleaved gate
// and up rows. In the output projection they are eight channels apart.
template<bool NV,bool Up,bool Grouped>
__global__ void wm_experts_inkling_mma(float *out,const uint *x,const uint *w,const float *routes,
                           wm_params p,uint top,uint rows,const uint *used,const wm_tile *tiles) {
    uint tile=blockIdx.y;
    if (Grouped && (tile>=*used || !tiles[tile].span)) return;
    uint span=Grouped ? tiles[tile].span : 1;
    uint expert=Grouped ? tiles[tile].expert : uint(routes[2*tile]);
    uint lane=threadIdx.x,g=lane/4,l=lane%4;
    uint row=(blockIdx.x*4+threadIdx.y)*(Up ? 8 : 16)+g;
    uint r=(expert*p.stride+row)*(Up ? 2 : 1);
    constexpr uint delta=Up ? 1 : 8;
    uint pitch=p.width/(NV ? 8 : 4);
    const uint *ws=w+p.elements/(NV ? 8 : 4), *xs=x+rows*pitch;
    float factor=NV ? wm_float(ws[p.elements/64+1+expert]) : 1.f;
    const float *outer=reinterpret_cast<const float *>(xs+rows*p.width/64);
    constexpr int Fragments=Grouped ? 4 : 1;
    uint slots[Fragments],inputs[Fragments];
    #pragma unroll
    for (int u=0;u<Fragments;u++) {
        uint slot=Grouped ? tiles[tile+(span>2 ? u/2 : 0)].slots[(u%2)*8+g] : tile;
        slots[u]=slot;
        inputs[u]=slot==~0u ? 0 : (Up ? slot/top : slot);
    }
    float acc[Fragments][4]={};
    #pragma unroll 2
    for (uint k=0;k<pitch;k+=8) {
        const uint *a=w+r*pitch+k+l;
        uint s=((r+(l%2)*delta)*pitch+k)/8;
        uint sa=NV ? ws[s] : reinterpret_cast<const unsigned char *>(ws)[s];
        #pragma unroll
        for (int u=0;u<Fragments;u++) {
            if (Grouped && u>=span) break;
            uint j=inputs[u]*pitch+k;
            const uint *b=x+j+l;
            uint sb=NV ? xs[j/8] : reinterpret_cast<const unsigned char *>(xs)[j/8];
            float *d=acc[u];
            if (NV) {
                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                    : "r"(a[0]),"r"(a[delta*pitch]),"r"(a[4]),"r"(a[delta*pitch+4]),
                      "r"(b[0]),"r"(b[4]),"r"(sa),"r"(sb));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                    : "r"(a[0]),"r"(a[delta*pitch]),"r"(a[4]),"r"(a[delta*pitch+4]),
                      "r"(b[0]),"r"(b[4]),"r"(sa),"r"(sb));
            }
        }
    }
    #pragma unroll
    for (int u=0;u<Fragments;u++) {
        if (u>=span) break;
        #pragma unroll
        for (int i=0;i<(Grouped ? 2 : 1);i++) {
            uint slot=Grouped ? __shfl_sync(0xffffffff,slots[u],(2*l+i)*4) : tile;
            if (slot==~0u || (!Grouped && l)) continue;
            uint dest=slot*p.stride+row;
            float scale=NV ? factor*outer[Up ? slot/top : slot] : 1.f;
            float a=wm_ink_bf(acc[u][i]*scale);
            float b=wm_ink_bf(acc[u][i+2]*scale);
            if (Up) out[dest]=wm_ink_gate(a,b)*routes[2*slot+1];
            else {
                out[dest]=a;
                out[dest+8]=b;
            }
        }
    }
}

__global__ void wm_experts_inkling_combine(float *out,const float *parts,wm_params p) {
    uint i=blockIdx.x*128+threadIdx.x;
    if (i>=p.stride) return;
    float v=0;
    for (uint j=0;j<p.headsPerKV;j++) v+=parts[(blockIdx.y*p.headsPerKV+j)*p.stride+i];
    out[blockIdx.y*p.outStep+i]=v;
}

template<bool NV,bool Grouped>
static void wm_launch_experts_inkling_low(cudaStream_t stream,const wm_op &up,wm_params p,const wm_op &down,wm_params q,
                       uint *packed,float *parts,uint nt,const uint *used,const wm_tile *tiles) {
    const float *choices=(const float *)up.y;
    uint top=q.headsPerKV,slots=p.batch*top;
    uint batches=Grouped ? nt : slots;
    wm_experts_inkling_pack<NV><<<p.batch,256,0,stream>>>(packed,(const float *)up.x,p.width,p.xStep,p.batch);
    wm_experts_inkling_mma<NV,true,Grouped><<<dim3(p.stride/32,batches),dim3(32,4),0,stream>>>(
        (float *)up.out,packed,(const uint *)up.weight,choices,p,top,p.batch,used,tiles);
    wm_experts_inkling_pack<NV><<<slots,256,0,stream>>>(packed,(const float *)up.out,q.width,q.width,slots);
    wm_experts_inkling_mma<NV,false,Grouped><<<dim3(q.stride/64,batches),dim3(32,4),0,stream>>>(
        parts,packed,(const uint *)down.weight,choices,q,top,slots,used,tiles);
    wm_experts_inkling_combine<<<dim3((q.stride+127)/128,q.batch),128,0,stream>>>((float *)down.out,parts,q);
}
#endif
