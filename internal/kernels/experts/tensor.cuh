#if CUDART_VERSION >= 12000
#include <cuda_fp8.h>
#endif

// Convert each input token once. Every expert slot referring to the same
// token shares its packed row, including the BF16 residual.
__global__ void wm_experts_pack_inputs(uint4 *dst,const float *x,wm_params p) {
    uint j=blockIdx.x*128+threadIdx.x, t=blockIdx.y;
    if (j>=p.width/4) return;
    // The four lanes addressing one output row each consume 16
    // consecutive channels of its weights across the four MMA steps.
    uint offset=t*p.xStep+(j/16)*64+2*((j/4)%4)+16*(j%4);
    auto v=reinterpret_cast<const float2 *>(x+offset);
    uint2 a=wm_bf_planes(v[0]), b=wm_bf_planes(v[4]);
    dst[t*(p.width/4)+j]=make_uint4(a.x,b.x,a.y,b.y);
}

template<int Bits>
__device__ __forceinline__ uint2 wm_pair_bf(uint pair,float scale,float bias) {
    constexpr uint mask=(1u<<Bits)-1;
    float2 v=make_float2(float(pair&mask)*scale+bias,float((pair>>Bits)&mask)*scale+bias);
    return wm_bf_planes(v);
}

__device__ __forceinline__ uint wm_mx_pair_bf(uint codes,float scale) {
#ifdef WM_SM12_FP4
    __half2 pair=__nv_cvt_fp4x2_to_halfraw2((unsigned char)codes,__NV_E2M1);
    float2 f=__half22float2(pair);
    __nv_bfloat162 v=__floats2bfloat162_rn(f.x*scale,f.y*scale);
#else
    __nv_bfloat162 v=__floats2bfloat162_rn(wm_mx(codes,scale),wm_mx(codes>>4,scale));
#endif
    uint bits;
    memcpy(&bits,&v,sizeof(uint));
    return bits;
}

// A power-of-two block scale preserves the E4M3 significand in BF16.
__device__ __forceinline__ uint wm_mxfp8_pair_bf(unsigned short codes,float scale) {
#if CUDART_VERSION >= 12000
    __half2 pair=__nv_cvt_fp8x2_to_halfraw2(codes,__NV_E4M3);
    float2 f=__half22float2(pair);
#else
    float2 f=make_float2(wm_e4m3(codes&127)*(codes&128 ? -1 : 1),
                         wm_e4m3((codes>>8)&127)*(codes&32768 ? -1 : 1));
#endif
    __nv_bfloat162 v=__floats2bfloat162_rn(f.x*scale,f.y*scale);
    uint bits;
    memcpy(&bits,&v,sizeof(uint));
    return bits;
}

// Repack the two token results across adjacent rows for the down
// projection. The even lane keeps the first token, the odd lane the second.
__device__ __forceinline__ uint2 wm_bf_exchange(float a,float b,bool odd) {
    float other=__shfl_xor_sync(0xffffffff,odd ? a : b,4);
    return wm_bf_planes(odd ? make_float2(other,b) : make_float2(a,other));
}

// INT4 gate/up shares one input tile across 64 channels (eight warps).
// Other formats use the direct loads and four warps per block.
template<int Format>
constexpr uint wm_up_warps=Format==4 ? 8 : 4;

// Keep gate and up in the two row halves of the same accumulator.
template<bool Up,int Format>
__global__ void wm_experts_tensor_bf16(float *__restrict__ out,const uint4 *__restrict__ x,const uint *__restrict__ w,
                              wm_params p,const uint *used,const wm_tile *tiles) {
    constexpr bool MX=Format==WM_MXFP4, Split=Format==4 || Format==8;
    constexpr bool Gate=Up && !MX;
    constexpr bool Ink=Format==WM_EXPERT_NVFP4 || Format==WM_MXFP8;
    constexpr uint Warps=Up ? wm_up_warps<Format> : 4;
    constexpr uint Step=Up ? 4 : 64;
    uint tile=blockIdx.y;
    if (tile>=*used || !tiles[tile].span) return;
    uint span=tiles[tile].span;
    uint lane=threadIdx.x, g=lane/4, l=lane%4;
    uint row=(blockIdx.x*Warps+threadIdx.y)*(Gate ? 8 : 16)+g;
    uint expert=tiles[tile].expert;
    // Inkling stores a gate followed by its up row for each channel.
    uint r0=expert*p.stride*(Gate ? 2 : 1)+row*(Gate && Ink ? 2 : 1);
    uint r1=r0+(Gate ? (Ink ? 1 : p.stride) : 8);
    uint base[2]={r0*(p.width/64),r1*(p.width/64)};
    // The first projection addresses tokens directly. Missing rows use
    // a valid input but their outputs are never consumed by the reduction.
    // A staging warp only loads its own group of eight slots.
    uint offsets[Format==4 ? 1 : 4];
    #pragma unroll
    for (uint i=0;i<(Format==4 ? 1 : 4);i++) {
        uint u=Format==4 ? threadIdx.y%4 : i;
        if (Up) {
            uint slot=tiles[tile+(span>2 ? u/2 : 0)].slots[(u%2)*8+g];
            uint token=slot==~0u ? 0 : slot/(p.yStep/2);
            offsets[i]=token*(p.width/4)+l;
        } else {
            offsets[i]=(tile+u/2)*p.width*4+(u%2)*32+lane;
        }
    }
    float acc[4][4]={};
    // Four MMA steps by four groups of eight slots. Only INT4 stages
    // the packed high and residual planes, using 8 KiB per block.
    __shared__ uint4 inputs[Format==4 ? 16*32 : 1];
    #pragma unroll 1
    for (uint k=0;k<p.width/64;k++) {
        if (Format==4) {
            __syncthreads();
            #pragma unroll
            for (uint i=threadIdx.y;i<16;i+=Warps) {
                uint u=i%4, j=i/4;
                if (u<span) inputs[i*32+lane]=x[offsets[0]+(k*4+j)*Step];
            }
        }
        wm_affine a[2];
        uint scales[2];
        uint2 words[2];
        uint4 octets[2], bf[2][2];
        #pragma unroll
        for (int i=0;i<2;i++) {
            uint idx=base[i]+k;
            if (Format==1) {
                auto v=reinterpret_cast<const uint4 *>(w)+idx*8+2*l;
                bf[i][0]=v[0];
                bf[i][1]=v[1];
            } else {
                if (MX || Format==WM_MXFP8)
                    scales[i]=reinterpret_cast<const unsigned short *>(w+p.elements/(MX ? 8 : 4))[idx];
                else if (Format==WM_EXPERT_NVFP4) scales[i]=w[p.elements/8+idx];
                else if (Format==4) a[i]=wm_affine4(w,idx*8+2*l,p);
                else {
                    uint base=p.elements/4+idx;
                    a[i].scale=wm_float(w[base]);
                    a[i].bias=wm_float(w[base+p.elements/64]);
                }
                if (Format==8 || Format==WM_MXFP8) octets[i]=reinterpret_cast<const uint4 *>(w)[idx*4+l];
                else words[i]=reinterpret_cast<const uint2 *>(w)[idx*4+l];
            }
        }
        if (Format==4) __syncthreads();
        #pragma unroll
        for (int j=0;j<4;j++) {
            uint2 pair[4];
            #pragma unroll
            for (int i=0;i<2;i++) {
                if (Format==1) {
                    pair[i].x=reinterpret_cast<const uint *>(&bf[i][0])[j];
                    pair[i+2].x=reinterpret_cast<const uint *>(&bf[i][1])[j];
                } else if (Format==8) {
                    auto bytes=reinterpret_cast<const unsigned short *>(&octets[i]);
                    pair[i]=wm_pair_bf<8>(bytes[j],a[i].scale,a[i].bias);
                    pair[i+2]=wm_pair_bf<8>(bytes[j+4],a[i].scale,a[i].bias);
                } else if (Format==WM_MXFP8) {
                    uint e=(scales[i]>>(8*(l/2)))&255u;
                    float scale=e ? wm_float(e<<23) : 0x1p-127f;
                    auto bytes=reinterpret_cast<const unsigned short *>(&octets[i]);
                    pair[i].x=wm_mxfp8_pair_bf(bytes[j],scale);
                    pair[i+2].x=wm_mxfp8_pair_bf(bytes[j+4],scale);
                } else if (Format==WM_EXPERT_NVFP4) {
                    // E2M1 * E4M3 fits exactly in BF16. Apply the expert
                    // scale just once after accumulating the dot product.
                    float scale=wm_e4m3((scales[i]>>(8*l))&255u);
                    pair[i].x=wm_mx_pair_bf(words[i].x>>(8*j),scale);
                    pair[i+2].x=wm_mx_pair_bf(words[i].y>>(8*j),scale);
                } else if (MX) {
                    uint e=(scales[i]>>(8*(l/2)))&255u;
                    float scale=e ? wm_float(e<<23) : 0x1p-127f;
                    pair[i].x=wm_mx_pair_bf(words[i].x>>(8*j),scale);
                    pair[i+2].x=wm_mx_pair_bf(words[i].y>>(8*j),scale);
                } else {
                    pair[i]=wm_pair_bf<4>(words[i].x>>(8*j),a[i].scale,a[i].bias);
                    pair[i+2]=wm_pair_bf<4>(words[i].y>>(8*j),a[i].scale,a[i].bias);
                }
            }
            #pragma unroll
            for (int u=0;u<4;u++) {
                if ((!Up || Format==4) && u>=span) continue;
                uint4 v=Format==4 ? inputs[(j*4+u)*32+lane] : x[offsets[u]+(k*4+j)*Step];
                wm_mma_bf(acc[u],pair[0].x,pair[1].x,pair[2].x,pair[3].x,v.x,v.y);
                wm_mma_bf(acc[u],pair[0].x,pair[1].x,pair[2].x,pair[3].x,v.z,v.w);
                if (Split) wm_mma_bf(acc[u],pair[0].y,pair[1].y,pair[2].y,pair[3].y,v.x,v.y);
                if (Split) wm_mma_bf(acc[u],pair[0].y,pair[1].y,pair[2].y,pair[3].y,v.z,v.w);
            }
        }
    }
    #pragma unroll
    for (int u=0;u<4;u++) {
        if (u>=span) continue;
        if (Format==WM_EXPERT_NVFP4) {
            float scale=wm_float(w[p.elements/8+p.elements/64+1+expert]);
            #pragma unroll
            for (int i=0;i<4;i++) acc[u][i]*=scale;
        }
        if (Up) {
            // Write directly into the down projection's tiled input.
            // Qwen produces eight rows per warp, so neighboring warps
            // write disjoint halves of each high and residual pair.
            uint channel=row%64, tok=l*2+(g&1);
            uint id=(tile+u/2)*p.stride*4+(row/64)*256+((channel%8)/2)*64+(u%2)*32+tok*4+channel/16;
            auto dst=reinterpret_cast<uint4 *>(out)+id;
            if (Gate) {
                float a=Ink ? wm_ink_gate(acc[u][0],acc[u][2]) : wm_expert_gate(acc[u][0],p)*acc[u][2];
                float b=Ink ? wm_ink_gate(acc[u][1],acc[u][3]) : wm_expert_gate(acc[u][1],p)*acc[u][3];
                uint2 bits=wm_bf_exchange(a,b,g&1);
                uint *q=reinterpret_cast<uint *>(dst)+(channel%16)/8;
                q[0]=bits.x;
                q[2]=bits.y;
            } else {
                float sq[4];
                #pragma unroll
                for (int i=0;i<4;i++) {
                    float a=fmaxf(0.0f,16.0f*tanhf(acc[u][i]/16.0f));
                    sq[i]=a*a;
                }
                uint2 a=wm_bf_exchange(sq[0],sq[1],g&1);
                uint2 b=wm_bf_exchange(sq[2],sq[3],g&1);
                *dst=make_uint4(a.x,b.x,a.y,b.y);
            }
        } else {
            #pragma unroll
            for (int i=0;i<2;i++) {
                uint slot=tiles[tile+u/2].slots[(u%2)*8+2*l+i];
                if (slot==~0u) continue;
                uint dst=slot*p.stride+row;
                out[dst]=acc[u][i];
                out[dst+8]=acc[u][i+2];
            }
        }
    }
}

template<int Format>
static void wm_launch_experts_tensor(cudaStream_t stream,const wm_op &up,wm_params p,const wm_op &down,wm_params q,
                           uint *scratch,uint *hidden,uint nt,const uint *used,const wm_tile *tiles) {
    auto x=reinterpret_cast<uint4 *>(scratch);
    wm_experts_pack_inputs<<<dim3((p.width+511)/512,p.batch),128,0,stream>>>(x,(const float *)up.x,p);
    constexpr uint Warps=wm_up_warps<Format>, Rows=Warps*(Format==WM_MXFP4 ? 16 : 8);
    wm_experts_tensor_bf16<true,Format><<<dim3(p.stride/Rows,nt),dim3(32,Warps),0,stream>>>(
        (float *)hidden,x,(const uint *)up.weight,p,used,tiles);
    wm_experts_tensor_bf16<false,Format><<<dim3(q.stride/64,nt),dim3(32,4),0,stream>>>(
        (float *)scratch,(const uint4 *)hidden,(const uint *)down.weight,q,used,tiles);
}
