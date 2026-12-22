#include <type_traits>
#include <cuda_bf16.h>
#include <mma.h>

#ifdef WM_SM12_FP4
#include <cuda_fp4.h>
#endif

// Muse's W4A16 path expands each packed word directly to FP16. For
// high-precision projections, split into high and residual BF16 planes.
// Apply both NVFP4 scales before splitting. Moving the global scale
// past the dot can change rounding in a later calibrated projection.
template<int Format,bool Half>
__device__ __forceinline__ uint4 wm_tensor_weight(const uint *w,uint index,wm_params p,uint4 &residual) {
    if (Format==1) return *reinterpret_cast<const uint4 *>(w+index/2);
    uint code;
    uint2 bytes;
    if (Format==8) bytes=reinterpret_cast<const uint2 *>(w)[index/8];
    else code=w[index/8];
    wm_affine scale;
    if (Format==WM_NVFP4) {
        scale.scale=wm_nv_scale(w,index,p.elements);
    } else if (Format==8) {
        uint base=p.elements/4+index/64;
        scale.scale=wm_float(w[base]);
        scale.bias=wm_float(w[base+p.elements/64]);
    } else {
        p.format=Format;
        scale=wm_affine4(w,index/8,p);
    }
    uint4 packed;
    #pragma unroll
    for (uint j=0;j<4;j++) {
        float2 f;
        if (Format==WM_NVFP4) {
#ifdef WM_SM12_FP4
            __half2 v=__nv_cvt_fp4x2_to_halfraw2((unsigned char)(code>>(8*j)),__NV_E2M1);
            f=__half22float2(v);
            f.x*=scale.scale; f.y*=scale.scale;
#else
            f=make_float2(wm_mx(code>>(8*j),scale.scale),wm_mx(code>>(8*j+4),scale.scale));
#endif
        } else if (Format==8) {
            uint pair=reinterpret_cast<unsigned short *>(&bytes)[j];
            f.x=float(pair&255u)*scale.scale+scale.bias;
            f.y=float(pair>>8)*scale.scale+scale.bias;
        } else {
            f.x=float((code>>(8*j))&15u)*scale.scale+scale.bias;
            f.y=float((code>>(8*j+4))&15u)*scale.scale+scale.bias;
        }
        if (Half) {
            reinterpret_cast<__half2 *>(&packed)[j]=__float22half2_rn(f);
            continue;
        }
        __nv_bfloat162 h=__float22bfloat162_rn(f);
        reinterpret_cast<__nv_bfloat162 *>(&packed)[j]=h;
        if (Format!=1) {
            float2 g=__bfloat1622float2(h);
            reinterpret_cast<__nv_bfloat162 *>(&residual)[j]=__floats2bfloat162_rn(f.x-g.x,f.y-g.y);
        }
    }
    return packed;
}

__device__ __forceinline__ uint2 wm_bf_planes(float2 f) {
    __nv_bfloat162 hi=__float22bfloat162_rn(f);
    float2 h=__bfloat1622float2(hi);
    __nv_bfloat162 lo=__floats2bfloat162_rn(f.x-h.x,f.y-h.y);
    uint2 bits;
    memcpy(&bits.x,&hi,sizeof(uint));
    memcpy(&bits.y,&lo,sizeof(uint));
    return bits;
}

__device__ __forceinline__ void wm_mma_bf(float *v,uint a,uint b,uint c,uint d,uint x,uint y) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
#endif
}

// Wide layers reuse each input row across many output tiles. Round
// to FP16 once, grouping 32-column strips so each warp reads adjacent
// token rows in one contiguous span. The stream reuses the same workspace.
template<bool Gate=false>
__global__ void wm_projection_prepare_half(uint4 *packed,const float *x,wm_params p,const float *up=nullptr) {
    uint t=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    if (j>=p.width/8) return;
    auto v=reinterpret_cast<const float2 *>(x+t*p.xStep+j*8);
    uint4 value;
    #pragma unroll
    for (int i=0;i<4;i++) {
        float2 a=v[i];
        if (Gate) {
            float2 b=reinterpret_cast<const float2 *>(up+t*p.yStep+j*8)[i];
            a=make_float2(wm_gate_value(a.x,b.x),wm_gate_value(a.y,b.y));
        }
        reinterpret_cast<__half2 *>(&value)[i]=__float22half2_rn(a);
    }
    packed[(j/4)*p.batch*4+4*t+j%4]=value;
}

// BF16 source projections keep the leading and residual parts of the
// activation in adjacent strips. A lane takes four channels from each
// 16-channel half to match the tiled kernel's reduction order.
__global__ void wm_projection_prepare_bf16(uint4 *dst,const float *x,wm_params p) {
    uint t=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    if (j>=p.width/8) return;
    auto v=reinterpret_cast<const float2 *>(x+t*p.xStep+(j/4)*32+(j%4)*4);
    uint4 hi,lo;
    #pragma unroll
    for (int i=0;i<4;i++) {
        uint2 pair=wm_bf_planes(v[(i/2)*8+i%2]);
        reinterpret_cast<uint *>(&hi)[i]=pair.x;
        reinterpret_cast<uint *>(&lo)[i]=pair.y;
    }
    uint base=(j/4)*p.batch*8+4*t+j%4;
    dst[base]=hi;
    dst[base+p.batch*4]=lo;
}

template<bool Half>
using wm_tensor_input=typename std::conditional<Half,uint4,float>::type;

// Blocks share a 64x32 or 128x64 weight/token tile. Each warp handles
// 32 output rows. The smaller shape keeps more SMs busy on narrow
// projections. Only partial and wrapping tiles need a scratch store.
template<int Format,int Parts,bool Half=false,bool Mix=false,bool LowLow=false>
__global__ void wm_projection_dense_tensor(float *__restrict__ out,const wm_tensor_input<Half> *__restrict__ x,
                               const uint *__restrict__ w,wm_params p,bool reuse,const float *norm=nullptr) {
#if __CUDA_ARCH__ >= 800
    static_assert(!Half || Format==WM_FRACTIONAL || Format==WM_NVFP4 || Format==4 || Format==8,
                  "single-plane FP16 requires packed weights");
    using namespace nvcuda;
    constexpr uint LD=40, Tokens=Parts*32;
    constexpr bool Split=Format!=1 && !Half;
    using Scalar=typename std::conditional<Half,__half,__nv_bfloat16>::type;
    __shared__ __align__(32) Scalar a[Half?1:2][Tokens][LD], b[Split ? 2 : 1][2*Tokens][LD];
    using A=wmma::fragment<wmma::matrix_a,16,16,16,Scalar,wmma::row_major>;
    using B=wmma::fragment<wmma::matrix_b,16,16,16,Scalar,wmma::col_major>;
    wmma::fragment<wmma::accumulator,16,16,16,float> c[Parts][2];
    uint tid=threadIdx.x, warp=tid/32;
    uint t0=(reuse ? blockIdx.x : blockIdx.y)*Tokens;
    uint row=(reuse ? blockIdx.y : blockIdx.x)*2*Tokens;
    uint tm=(warp/(2*Parts))*16*Parts, rn=(warp%(2*Parts))*32;
    uint r=tid/4, col=(tid%4)*8;
    #pragma unroll
    for (int i=0;i<Parts;i++)
        #pragma unroll
        for (int j=0;j<2;j++) wmma::fill_fragment(c[i][j],0.0f);
    for (uint k=0;k<p.width;k+=32) {
        uint4 v0,v1;
        // The Qwen mixer needs 32 channels from each of four streams.
        // Load them in place of 128 consecutive projection rows.
        uint rid=Mix ? blockIdx.x*32+r%32+(r/32)*2048 : row+r;
        uint4 w0=wm_tensor_weight<Format,Half>(w,rid*p.width+k+col,p,v0);
        uint4 w1=wm_tensor_weight<Format,Half>(w,(rid+(Mix ? 4096 : Tokens))*p.width+k+col,p,v1);
        uint4 hi,lo;
        uint token=t0+r<p.batch ? t0+r : 0;
        if (Half) {
            hi=reinterpret_cast<const uint4 *>(x)[(k/32)*p.batch*4+4*token+col/8];
        } else {
            const float4 *src=reinterpret_cast<const float4 *>(x)+(token*p.xStep+k+col)/4;
            float4 v[2]={src[0],src[1]};
            #pragma unroll
            for (int i=0;i<4;i++) {
                float2 f=reinterpret_cast<float2 *>(v)[i];
                __nv_bfloat162 h=__float22bfloat162_rn(f);
                float2 g=__bfloat1622float2(h);
                reinterpret_cast<__nv_bfloat162 *>(&hi)[i]=h;
                reinterpret_cast<__nv_bfloat162 *>(&lo)[i]=__floats2bfloat162_rn(f.x-g.x,f.y-g.y);
            }
        }
        __syncthreads();
        *reinterpret_cast<uint4 *>(&b[0][r][col])=w0;
        *reinterpret_cast<uint4 *>(&b[0][r+Tokens][col])=w1;
        if (Split) {
            *reinterpret_cast<uint4 *>(&b[1][r][col])=v0;
            *reinterpret_cast<uint4 *>(&b[1][r+Tokens][col])=v1;
        }
        *reinterpret_cast<uint4 *>(&a[0][r][col])=hi;
        if (!Half) *reinterpret_cast<uint4 *>(&a[1][r][col])=lo;
        __syncthreads();
        #pragma unroll
        for (int z=0;z<32;z+=16) {
            B wt[2],resid[2];
            #pragma unroll
            for (int j=0;j<2;j++) {
                wmma::load_matrix_sync(wt[j],&b[0][rn+j*16][z],LD);
                if (Split) wmma::load_matrix_sync(resid[j],&b[1][rn+j*16][z],LD);
            }
            #pragma unroll
            for (int i=0;i<Parts;i++) {
                A hi,lo;
                wmma::load_matrix_sync(hi,&a[0][tm+i*16][z],LD);
                if (!Half) wmma::load_matrix_sync(lo,&a[1][tm+i*16][z],LD);
                #pragma unroll
                for (int j=0;j<2;j++) {
                    wmma::mma_sync(c[i][j],hi,wt[j],c[i][j]);
                    if (!Half) wmma::mma_sync(c[i][j],lo,wt[j],c[i][j]);
                    if (Split) {
                        wmma::mma_sync(c[i][j],hi,resid[j],c[i][j]);
                        if (LowLow) wmma::mma_sync(c[i][j],lo,resid[j],c[i][j]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // The weights always have space for one 16x16 FP32 tile per warp,
    // including the single-plane FP16 specialization.
    float *scratch=reinterpret_cast<float *>(b)+warp*256;
    if (Mix) {
        // Four warps consume each half of the token tile. Reuse the
        // two operand buffers for their 16x128 gate matrices, then
        // reduce in stream order without writing gates to global RAM.
        static_assert(!Mix || (Parts==2 && !Half), "mixer needs both full operand buffers");
        float *g=warp<4 ? reinterpret_cast<float *>(a) : reinterpret_cast<float *>(b);
        #pragma unroll
        for (uint i=0;i<2;i++) {
            if (i) __syncthreads();
            wmma::store_matrix_sync(g+rn,c[i][0],128,wmma::mem_row_major);
            wmma::store_matrix_sync(g+rn+16,c[i][1],128,wmma::mem_row_major);
            __syncthreads();
            uint ch=blockIdx.x*32+tid%32;
            #pragma unroll
            for (uint local=warp%4;local<16;local+=4) {
                uint t=t0+tm+i*16+local;
                if (t<p.batch) {
                    float v=0;
                    #pragma unroll
                    for (uint j=0;j<4;j++) v+=norm[t*8192+j*2048+ch]*wm_sigmoid(g[local*128+j*32+tid%32]);
                    out[t*2048+ch]=v*.25f;
                }
            }
        }
        return;
    }
    uint pitch=p.stride ? p.stride : p.outStep;
    #pragma unroll
    for (int i=0;i<Parts;i++) {
        uint t=t0+tm+i*16;
        if (t>=p.batch) return;
        uint slot=p.stride ? wm_slot(p.position+t,p) : t;
        #pragma unroll
        for (int j=0;j<2;j++) {
            auto &tile=c[i][j];
            uint first=row+rn+j*16;
            if (t+16<=p.batch && (!p.slots || slot+16<=p.slots)) {
                wmma::store_matrix_sync(out+slot*pitch+first,tile,pitch,wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync(scratch,tile,16,wmma::mem_row_major);
                __syncwarp();
                for (uint m=tid%32;m<256;m+=32) {
                    uint tok=t+m/16;
                    uint dst=p.stride ? wm_slot(p.position+tok,p) : tok;
                    if (tok<p.batch) out[dst*pitch+first+m%16]=scratch[m];
                }
                __syncwarp();
            }
        }
    }
#endif
}

static inline bool wm_wide_projection(wm_params p) {
    return p.batch>=48 && p.groups%128==0 && p.groups>=512;
}

// Only INT4 KV requires the product of the two residual planes. Rounding
// across a code boundary there can change a full attention row. Choose
// the accumulation order once, outside the inner matrix loop.
template<int Format,int Parts,bool Half=false,bool Mix=false>
static void wm_launch_projection_tensor_product(cudaStream_t stream,dim3 grid,float *out,const wm_tensor_input<Half> *x,
                              const uint *w,wm_params p,bool reuse,const float *norm=nullptr) {
    constexpr uint Threads=128*Parts;
    if (!Half && Format!=1 && p.kvBits==4)
        wm_projection_dense_tensor<Format,Parts,Half,Mix,true><<<grid,Threads,0,stream>>>(out,x,w,p,reuse,norm);
    else
        wm_projection_dense_tensor<Format,Parts,Half,Mix><<<grid,Threads,0,stream>>>(out,x,w,p,reuse,norm);
}

template<int Format,bool Half=false>
static void wm_launch_projection_tensor(cudaStream_t stream,float *out,const wm_tensor_input<Half> *x,const uint *w,wm_params p,int l2) {
    // When the weights exceed L2, schedule adjacent token tiles together
    // so they reuse the same weights before advancing to the next rows.
    size_t bytes=Format==1 ? size_t(p.elements)*2 : Format==8 ? p.elements : p.elements/2;
    bool reuse=bytes>=size_t(l2);
    bool wide=wm_wide_projection(p);
    uint tokens=wide ? 64 : 32;
    uint nt=(p.batch+tokens-1)/tokens, nr=p.groups/(2*tokens);
    dim3 blocks=reuse ? dim3(nt,nr) : dim3(nr,nt);
    if (wide) wm_launch_projection_tensor_product<Format,2,Half>(stream,blocks,out,x,w,p,reuse);
    else wm_launch_projection_tensor_product<Format,1,Half>(stream,blocks,out,x,w,p,reuse);
}

// Each warp multiplies 64 output rows by 32 BF16 or 64 FP16
// prompt tokens. The two operands have identical channel permutations
// so packed weights can go directly from registers to the tensor core.
template<int Format>
__global__ void wm_projection_tile(float *out,const uint4 *x,const uint *w,wm_params p) {
#if __CUDA_ARCH__ >= 800
    constexpr bool BF=Format==1;
    constexpr uint Tokens=BF ? 32 : 64;
    uint g=threadIdx.x/4, l=threadIdx.x%4;
    uint t=blockIdx.x*Tokens, row=blockIdx.y*64;
    float acc[4][Tokens/8][4]={};
    // Overlap the loads and unpacking of four 32-channel INT4 strips.
    // Each strip still accumulates in the same order.
    constexpr int Unroll=Format==4 || Format==WM_FRACTIONAL ? 4 : 1;
    #pragma unroll Unroll
    for (uint k=0;k<p.width;k+=32) {
        uint4 weight[8];
        #pragma unroll
        for (uint j=0;j<8;j++) {
            uint base=(row+j*8+g)*p.width+k;
            if (BF) {
                auto v=reinterpret_cast<const uint2 *>(w)[base/4+l];
                auto u=reinterpret_cast<const uint2 *>(w)[base/4+l+4];
                weight[j]=make_uint4(v.x,v.y,u.x,u.y);
            } else {
                uint4 unused;
                weight[j]=wm_tensor_weight<Format,true>(w,base+l*8,p,unused);
            }
        }
        #pragma unroll
        for (uint i=0;i<Tokens/8;i++) {
            uint token=min(t+i*8+g,p.batch-1);
            uint index=k/32*p.batch*(BF ? 8 : 4)+token*4+l;
            uint4 v=x[index], low;
            if (BF) low=x[index+p.batch*4];
            #pragma unroll
            for (uint j=0;j<4;j++) {
                float *m=acc[j][i];
                #pragma unroll
                for (uint z=0;z<2;z++) {
                    uint *a=reinterpret_cast<uint *>(&weight[j*2])+z*2;
                    uint *b=reinterpret_cast<uint *>(&weight[j*2+1])+z*2;
                    uint *u=reinterpret_cast<uint *>(&v)+z*2;
                    if (BF) {
                        uint *r=reinterpret_cast<uint *>(&low)+z*2;
                        wm_mma_bf(m,a[0],b[0],a[1],b[1],u[0],u[1]);
                        wm_mma_bf(m,a[0],b[0],a[1],b[1],r[0],r[1]);
                    } else asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(m[0]),"+f"(m[1]),"+f"(m[2]),"+f"(m[3])
                        : "r"(a[0]),"r"(b[0]),"r"(a[1]),"r"(b[1]),"r"(u[0]),"r"(u[1]));
                }
            }
        }
    }
    #pragma unroll
    for (uint i=0;i<Tokens/8;i++) {
        #pragma unroll
        for (uint j=0;j<4;j++) {
            #pragma unroll
            for (uint z=0;z<2;z++) {
                uint token=t+i*8+2*l+z;
                if (token>=p.batch) continue;
                uint base=token*p.outStep+row+16*j+g;
                out[base]=acc[j][i][z];
                out[base+8]=acc[j][i][z+2];
            }
        }
    }
#endif
}

static void wm_launch_projection_bf16_tile(cudaStream_t stream,float *out,const float *x,const uint *w,wm_params p,uint *scratch) {
    auto packed=reinterpret_cast<uint4 *>(scratch);
    wm_projection_prepare_bf16<<<dim3((p.width+2047)/2048,p.batch),256,0,stream>>>(packed,x,p);
    wm_projection_tile<1><<<dim3((p.batch+31)/32,p.groups/64),32,0,stream>>>(out,packed,w,p);
}

template<int Format>
static void wm_launch_projection_packed_half(cudaStream_t stream,float *out,const uint4 *packed,const uint *w,wm_params p,int l2) {
    constexpr uint wide=(Format==4 || Format==8) ? 2048 : 4096;
    if (!p.stride && p.groups>=wide && p.width>=wide) {
        dim3 blocks((p.batch+63)/64,p.groups/64);
        wm_projection_tile<Format><<<blocks,32,0,stream>>>(out,packed,w,p);
        return;
    }
    wm_launch_projection_tensor<Format,true>(stream,out,packed,w,p,l2);
}

static void wm_launch_projection_half(cudaStream_t stream,float *out,const uint4 *packed,const uint *w,wm_params p,int l2) {
    switch (p.format) {
        case 4: return wm_launch_projection_packed_half<4>(stream,out,packed,w,p,l2);
        case 8: return wm_launch_projection_packed_half<8>(stream,out,packed,w,p,l2);
        case WM_FRACTIONAL: return wm_launch_projection_packed_half<WM_FRACTIONAL>(stream,out,packed,w,p,l2);
        case WM_NVFP4: return wm_launch_projection_packed_half<WM_NVFP4>(stream,out,packed,w,p,l2);
    }
}
