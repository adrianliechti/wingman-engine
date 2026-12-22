// Native block-scaled MMA on Blackwell SM12x. The calibrated input
// scale belongs to this projection. Each group of 16 then gets one
// E4M3 scale. Keep the same packed layout for activations and weights.
#if defined(WM_SM12_FP4)
#include <cuda_fp4.h>
#include <cuda_fp8.h>

__global__ void wm_projection_pack_fp4(uint *packed, const float *x, const uint *weights, wm_params p) {
    const uint i=blockIdx.x*blockDim.x+threadIdx.x, t=blockIdx.y;
    if (i>=p.width/4) return;
    float4 v=reinterpret_cast<const float4 *>(x+t*p.xStep)[i];
    float peak=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1,4));
    peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2,4));
    float global=wm_float(weights[p.elements/8+p.elements/64+1]);
    __nv_fp8_e4m3 sf(peak/(6.0f*global));
    // The calibrated path uses a single rounded reciprocal per block.
    // Changing to per-value division changes E2M1 rounding near midpoints.
    float inv=sf.__x ? 1.0f/(float(sf)*global) : 0.0f;
    __nv_fp4x4_e2m1 pairs(make_float4(v.x*inv,v.y*inv,v.z*inv,v.w*inv));
    uint j=t*(p.width/4)+i;
    reinterpret_cast<unsigned short *>(packed)[j]=pairs.__x;
    if (!(i%4)) reinterpret_cast<unsigned char *>(packed+p.batch*(p.width/8))[j/4]=sf.__x;
}

// A is 16 weight rows. B is eight activation rows. The two low lanes
// in a quad supply A's scale vectors, lane zero supplies B's four scales.
template<int Tiles>
__global__ void wm_projection_dense_nvfp4(float *out, const uint *x, const uint *w, wm_params p) {
    const uint lane=threadIdx.x, g=lane/4, l=lane%4;
    const uint row=(blockIdx.x*blockDim.y+threadIdx.y)*16+g;
    const uint t0=blockIdx.y*8*Tiles;
    const uint n=p.width/8;
    const uint *ws=w+p.elements/8, *xs=x+p.batch*n;
    float acc[Tiles][4]={};
    for (uint k=0;k<n;k+=8) {
        const uint *a=w+row*n+k+l;
        uint scaleA=ws[((row+(l%2)*8)*n+k)/8];
        #pragma unroll
        for (int u=0;u<Tiles;u++) {
            uint t=t0+8*u+g;
            uint i=(t<p.batch ? t : 0)*n+k;
            uint scaleB=xs[i/8];
            const uint *b=x+i+l;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                : "+f"(acc[u][0]), "+f"(acc[u][1]), "+f"(acc[u][2]), "+f"(acc[u][3])
                : "r"(a[0]), "r"(a[8*n]), "r"(a[4]), "r"(a[8*n+4]),
                  "r"(b[0]), "r"(b[4]), "r"(scaleA), "r"(scaleB));
        }
    }
    float scale=wm_float(ws[p.elements/64])*wm_float(ws[p.elements/64+1]);
    #pragma unroll
    for (int u=0;u<Tiles;u++) {
        #pragma unroll
        for (uint i=0;i<2;i++) {
            uint t=t0+8*u+2*l+i;
            if (t<p.batch) {
                out[t*p.outStep+row]=acc[u][i]*scale;
                out[t*p.outStep+row+8]=acc[u][2+i]*scale;
            }
        }
    }
}

// Stage packed FP4 codes and their E4M3 scales once per 128x64 output
// tile. A warp computes 32x32 entries using four 64-channel steps per load.
__global__ void wm_projection_nvfp4_tile(float *out,const uint *x,const uint *w,wm_params p) {
    constexpr int Groups=4, K=Groups*8, Pitch=K+4, Rows=256/(K/4);
    __shared__ __align__(16) uint a[128][Pitch],b[64][Pitch];
    __shared__ __align__(16) uint s[192][Groups];
    const uint tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const uint g=lane/4, l=lane%4;
    const uint u0=blockIdx.y*128, t0=blockIdx.x*64;
    const uint n=p.width/8;
    const uint *ws=w+p.elements/8, *xs=x+p.batch*n;
    const uint wr=(warp%4)*32+g, wt=warp/4*32+g;
    const uint r=tid/(K/4), col=tid%(K/4)*4;
    float acc[2][4][4]={};
    for (uint k=0;k<n;k+=K) {
        uint4 wa[128/Rows],xb[64/Rows];
        #pragma unroll
        for (int i=0;i<128/Rows;i++)
            wa[i]=*reinterpret_cast<const uint4 *>(w+(u0+r+i*Rows)*n+k+col);
        #pragma unroll
        for (int i=0;i<64/Rows;i++) {
            uint t=t0+r+i*Rows;
            xb[i]=*reinterpret_cast<const uint4 *>(x+(t<p.batch ? t : 0)*n+k+col);
        }
        uint4 scale;
        if (tid<128) {
            scale=*reinterpret_cast<const uint4 *>(ws+((u0+tid)*n+k)/8);
        } else if (tid<192) {
            uint t=t0+tid-128;
            scale=*reinterpret_cast<const uint4 *>(xs+((t<p.batch ? t : 0)*n+k)/8);
        }
        __syncthreads();
        if (tid<192) *reinterpret_cast<uint4 *>(s[tid])=scale;
        #pragma unroll
        for (int i=0;i<128/Rows;i++) *reinterpret_cast<uint4 *>(&a[r+i*Rows][col])=wa[i];
        #pragma unroll
        for (int i=0;i<64/Rows;i++) *reinterpret_cast<uint4 *>(&b[r+i*Rows][col])=xb[i];
        __syncthreads();
        #pragma unroll
        for (int z=0;z<Groups;z++) {
            uint i=8*z+l;
            #pragma unroll
            for (int m=0;m<2;m++) {
                uint row=wr+m*16;
                uint scaleA=s[row+(l%2)*8][z];
                #pragma unroll
                for (int j=0;j<4;j++) {
                    uint t=wt+8*j;
                    uint scaleB=s[128+t][z];
                    float *v=acc[m][j];
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                        : "r"(a[row][i]), "r"(a[row+8][i]), "r"(a[row][i+4]), "r"(a[row+8][i+4]),
                          "r"(b[t][i]), "r"(b[t][i+4]), "r"(scaleA), "r"(scaleB));
                }
            }
        }
    }
    float scale=wm_float(ws[p.elements/64])*wm_float(ws[p.elements/64+1]);
    #pragma unroll
    for (int j=0;j<4;j++) {
        #pragma unroll
        for (int i=0;i<2;i++) {
            uint t=t0+wt-g+8*j+2*l+i;
            if (t<p.batch) {
                #pragma unroll
                for (int m=0;m<2;m++) {
                    uint r=u0+wr+m*16;
                    out[t*p.outStep+r]=acc[m][j][i]*scale;
                    out[t*p.outStep+r+8]=acc[m][j][i+2]*scale;
                }
            }
        }
    }
}

// For a single token, use all lanes on the inner dimension. E2M1 values
// multiplied by two are exact signed bytes. PRMT looks up four magnitudes
// and their signs in parallel, then DP4A evaluates four products.
__device__ __forceinline__ int wm_nv_bytes(uint codes) {
    uint idx=codes&0x7777u;
    uint mag=__byte_perm(0x03020100u,0x0c080604u,idx);
    uint neg=__byte_perm(0xfdfeff00u,0xf4f8fafcu,idx);
    // PRMT sign-extends the selected byte when bit 3 of a nibble is set.
    uint flags;
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(flags) : "r"(0x80808080u),"r"(codes));
    uint mask=(flags&0x01010101u)*255u;
    return int((mag&~mask)|(neg&mask));
}

template<int Tokens=1>
__global__ void wm_projection_nvfp4_dot(float *out,const uint *x,const uint *w,wm_params p) {
    const uint row=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    const uint n=p.width/8;
    const uint *ws=w+p.elements/8;
    uint first=blockIdx.y*Tokens;
    float sum[Tokens]={};
    for (uint k=lane;k<n;k+=32) {
        uint idx=row*n+k,a=w[idx];
        int al=wm_nv_bytes(a), ah=wm_nv_bytes(a>>16);
        uint shift=(k%8)/2*8;
        float sw=wm_e4m3((ws[idx/8]>>shift)&255);
        #pragma unroll
        for (int u=0;u<Tokens;u++) {
            uint j=(first+u<p.batch ? first+u : 0)*n+k;
            uint b=x[j];
            int lo=__dp4a(al,wm_nv_bytes(b),0);
            int v=__dp4a(ah,wm_nv_bytes(b>>16),lo);
            float sx=wm_e4m3((x[p.batch*n+j/8]>>shift)&255);
            sum[u]+=float(v)*sw*sx;
        }
    }
    #pragma unroll
    for (int u=0;u<Tokens;u++) {
        float v=wm_sum(sum[u]);
        if (!lane && first+u<p.batch)
            out[(first+u)*p.outStep+row]=v*0.25f*wm_float(ws[p.elements/64])*wm_float(ws[p.elements/64+1]);
    }
}
#endif
