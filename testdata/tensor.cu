// Wide projections may use one FP16 plane. Compare each packed format
// against a host reference with FP16 operands and FP32 accumulation.
#include <cuda_runtime.h>
#include "../internal/gpu/gpu.h"
#include "../internal/kernels/portable.h"
#include "../internal/kernels/projection/prefill.cuh"
#include "../internal/kernels/projection/muse_int24.cuh"
#include "../internal/kernels/convolution/causal.cuh"
#include "../internal/kernels/recurrent/delta.cuh"
#include "../internal/kernels/normalization/rms.cuh"
#include "../internal/kernels/residual/mistral.cuh"
#include "../internal/kernels/residual/streams.cuh"
#include "../internal/kernels/projection/tensor.cuh"
#include "../internal/kernels/experts/route.cuh"
#include "../internal/kernels/experts/tensor.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}

// Both the direct BF16 tile and the four mixer gates must preserve
// their reference reduction order, including partial and last rows.
static void bf16Projections() {
    constexpr uint width=8192, rows=512, batch=67, count=width*rows;
    constexpr uint xp=width+16, pitch=rows+8;
    uint *w,*scratch;
    float *x,*out,*ref;
    check(cudaMallocManaged(&w,count*sizeof(__nv_bfloat16)));
    check(cudaMalloc(&scratch,size_t(batch)*width*sizeof(uint)));
    check(cudaMallocManaged(&x,batch*xp*sizeof(float)));
    check(cudaMallocManaged(&out,batch*pitch*sizeof(float)));
    check(cudaMallocManaged(&ref,batch*pitch*sizeof(float)));
    for (uint i=0;i<batch*xp;i++) x[i]=float(rand()%10001-5000)/5000;
    for (uint i=0;i<count;i++)
        reinterpret_cast<__nv_bfloat16 *>(w)[i]=__float2bfloat16_rn(float(rand()%3001-1500)/1500);
    wm_params p={};
    p.format=1; p.elements=count; p.width=width; p.groups=rows;
    p.batch=batch; p.xStep=xp; p.outStep=pitch;
    wm_launch_projection_tensor<1>(nullptr,ref,x,w,p,0);
    wm_launch_projection_bf16_tile(nullptr,out,x,w,p,scratch);
    check(cudaDeviceSynchronize());
    for (uint t=0;t<batch;t++) for (uint r=0;r<rows;r++) {
        if (out[t*pitch+r]!=ref[t*pitch+r]) {
            std::fprintf(stderr,"BF16 tile token=%u row=%u differs\n",t,r);
            std::exit(1);
        }
    }
    // Voxtral's four encoder rows and six acoustic rows reuse a BF16
    // weight tile. Require the same reductions as independent rows.
    for (uint n : {4u,6u}) {
        p.batch=n;
        wm_projection_dense<<<dim3(rows,n),32>>>(ref,x,nullptr,w,p,nullptr);
        if (n==4) wm_projection_bf16_rows<4><<<rows/4,dim3(32,4)>>>(out,x,w,p);
        else wm_projection_bf16_rows<8><<<rows/4,dim3(32,4)>>>(out,x,w,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<n;t++) for (uint r=0;r<rows;r++) {
            if (out[t*pitch+r]!=ref[t*pitch+r]) {
                std::fprintf(stderr,"BF16 batch=%u token=%u row=%u differs\n",n,t,r);
                std::exit(1);
            }
        }
    }
    p.groups=4;
    for (uint n : {1u,2u,7u}) {
        p.first=batch-n; p.batch=n;
        wm_projection_dense<<<dim3(4,n),32>>>(ref,x,nullptr,w,p,nullptr);
        wm_projection_bf16_gate<<<dim3(4,n),256>>>(out,x,w,p);
        check(cudaDeviceSynchronize());
        for (uint t=p.first;t<batch;t++) for (uint r=0;r<4;r++) {
            if (out[t*pitch+r]!=ref[t*pitch+r]) {
                std::fprintf(stderr,"BF16 gate token=%u row=%u differs\n",t,r);
                std::exit(1);
            }
        }
    }
    p.width=2048; p.batch=batch; p.first=0;
    for (uint n : {1u,32u}) {
        p.groups=n;
        wm_projection_dense<<<dim3(n,batch),32>>>(ref,x,nullptr,w,p,nullptr);
        if (n==1) wm_projection_bf16_narrow<1,8><<<dim3(1,(batch+7)/8),32>>>(out,x,w,p);
        else wm_projection_bf16_narrow<8,2><<<dim3(4,(batch+7)/8),dim3(32,4)>>>(out,x,w,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<batch;t++) for (uint r=0;r<n;r++) {
            if (out[t*pitch+r]!=ref[t*pitch+r]) {
                std::fprintf(stderr,"BF16 narrow gate token=%u row=%u differs\n",t,r);
                std::exit(1);
            }
        }
    }
    check(cudaFree(scratch)); check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(out)); check(cudaFree(ref));
    std::printf("BF16 dense and gate projections pass\n");
}

template<int Width>
static void normalization() {
    constexpr uint batch=11;
    float *x,*out,*ref,*gain;
    check(cudaMallocManaged(&x,batch*Width*sizeof(float)));
    check(cudaMallocManaged(&out,batch*Width*sizeof(float)));
    check(cudaMallocManaged(&ref,batch*Width*sizeof(float)));
    check(cudaMallocManaged(&gain,Width*sizeof(float)));
    for (uint i=0;i<batch*Width;i++) x[i]=float(rand()%10001-5000)/5000;
    for (uint i=0;i<Width;i++) gain[i]=float(rand()%3001-1500)/1500;
    wm_params p={};
    p.eps=1e-5f; p.groups=1; p.width=p.xStep=p.outStep=Width;
    for (uint n : {1u,2u,batch}) for (uint mode : {0u,1u,2u}) {
        p.first=batch-n; p.batch=n; p.headsPerKV=mode;
        wm_normalization_rms<<<dim3(1,n),32>>>(ref,x,gain,nullptr,p,nullptr);
        wm_normalization_rms_wide<Width><<<n,256>>>(out,x,gain,p);
        check(cudaDeviceSynchronize());
        for (uint i=p.first*Width;i<batch*Width;i++) {
            if (out[i]!=ref[i]) {
                std::fprintf(stderr,"normalization width=%d batch=%u mode=%u index=%u differs\n",Width,n,mode,i);
                std::exit(1);
            }
        }
    }
    for (auto buf : {x,out,ref,gain}) check(cudaFree(buf));
    std::printf("normalization width=%d passes\n",Width);
}

// Exercise the second CUDA block and the partially filled last block.
// Check every FP16 bit separately from any tensor-core accumulation.
static void packedRows() {
    constexpr uint width=2272, pitch=width+12, batch=79;
    float *x;
    __half *packed;
    check(cudaMallocManaged(&x,batch*pitch*sizeof(float)));
    check(cudaMallocManaged(&packed,batch*width*sizeof(__half)));
    for (uint i=0;i<batch*pitch;i++) x[i]=float(int(i%8191)-4095)/523.f;
    wm_params p={};
    p.width=width; p.xStep=pitch; p.batch=batch;
    wm_projection_prepare_half<<<dim3((width+2047)/2048,batch),256>>>(reinterpret_cast<uint4 *>(packed),x,p);
    check(cudaDeviceSynchronize());
    for (uint t=0;t<batch;t++) for (uint j=0;j<width;j++) {
        uint offset=(j/32*batch+t)*32+j%32;
        if (__half_as_ushort(packed[offset])!=__half_as_ushort(__float2half_rn(x[t*pitch+j]))) {
            std::fprintf(stderr,"FP16 packing differs at token %u column %u\n",t,j);
            std::exit(1);
        }
    }
    // Compare the fused gate against the original FP32 expression
    // followed by a separate FP16 packing pass, including the tail.
    float *up,*ff;
    uint4 *ref;
    size_t bytes=batch*width*sizeof(__half);
    check(cudaMallocManaged(&up,batch*pitch*sizeof(float)));
    check(cudaMalloc(&ff,batch*pitch*sizeof(float)));
    check(cudaMallocManaged(&ref,bytes));
    for (uint i=0;i<batch*pitch;i++) up[i]=float(int(i%997)-498)/131.f;
    p.groups=width/32; p.yStep=p.outStep=pitch;
    wm_activation_gate<<<dim3(p.groups,batch),32>>>(ff,x,up,nullptr,p,nullptr);
    dim3 grid((width+2047)/2048,batch);
    wm_projection_prepare_half<<<grid,256>>>(ref,ff,p);
    wm_projection_prepare_half<true><<<grid,256>>>(reinterpret_cast<uint4 *>(packed),x,p,up);
    check(cudaDeviceSynchronize());
    if (std::memcmp(packed,ref,bytes)) {
        std::fprintf(stderr,"Muse gated FP16 packing differs\n");
        std::exit(1);
    }
    check(cudaFree(up));
    check(cudaFree(ff));
    check(cudaFree(ref));
    check(cudaFree(x));
    check(cudaFree(packed));
}

template<int Format>
static void project() {
    constexpr uint rows=512, width=768, count=rows*width;
    constexpr uint batch=79, slots=107, offset=101;
    constexpr uint xp=width+16, pitch=rows+8;
    constexpr float guard=1000000.f;
    uint *w,*scratch;
    float *x,*out;
    constexpr uint bits=Format==8 ? 8 : 4, codes=count*bits/32;
    check(cudaMallocManaged(&w,(codes+count/32)*sizeof(uint)));
    check(cudaMalloc(&scratch,size_t(batch)*width*sizeof(__half)));
    check(cudaMallocManaged(&x,batch*xp*sizeof(float)));
    check(cudaMallocManaged(&out,slots*pitch*sizeof(float)));
    std::vector<float> a(batch*width), b(count);
    for (uint i=0;i<codes;i++) w[i]=(uint(rand())<<16)^uint(rand());
    auto meta=w+codes;
    float global=0.029f;
    std::memcpy(meta+count/64,&global,sizeof(float));
    for (uint i=0;i<count;i++) {
        uint code=(w[i*bits/32]>>((bits*i)%32))&((1u<<bits)-1);
        float value;
        if (Format==4) {
            auto sf=reinterpret_cast<__nv_bfloat16 *>(meta)+2*(i/32);
            if (i%32==0) {
                sf[0]=__float2bfloat16_rn(float(1+rand()%32)/1024);
                sf[1]=__float2bfloat16_rn(-float(rand()%32)/128);
            }
            value=float(code)*__bfloat162float(sf[0])+__bfloat162float(sf[1]);
        } else if (Format==8) {
            auto sf=reinterpret_cast<float *>(meta)+i/64;
            if (i%64==0) {
                sf[0]=float(1+rand()%32)/16384;
                sf[count/64]=-float(rand()%32)/128;
            }
            value=float(code)*sf[0]+sf[count/64];
        } else if (Format==WM_FRACTIONAL) {
            auto sf=reinterpret_cast<__half *>(meta)+2*(i/256);
            if (i%256==0) {
                sf[0]=__float2half(float(1+rand()%32)/1024);
                sf[1]=__float2half(-float(12+rand()%7)/2);
            }
            value=(float(code)+__half2float(sf[1]))*__half2float(sf[0]);
        } else {
            auto sf=reinterpret_cast<unsigned char *>(meta)+i/16;
            if (i%16==0) *sf=rand()%80;
            float scale=*sf<8 ? float(*sf)/512 : std::ldexp(1+float(*sf%8)/8,*sf/8-7);
            constexpr float levels[]={0,.5f,1,1.5f,2,3,4,6};
            value=(code&8 ? -1.f : 1.f)*levels[code&7]*(scale*global);
        }
        b[i]=__half2float(__float2half(value));
    }
    for (uint t=0;t<batch;t++) for (uint j=0;j<width;j++) {
        x[t*xp+j]=float(rand()%10001-5000)/5000;
        a[t*width+j]=__half2float(__float2half(x[t*xp+j]));
    }
    wm_params p={};
    p.format=Format; p.elements=count; p.width=width; p.groups=rows; p.batch=batch; p.xStep=xp;
    for (int mode : {0,1,2}) {
        bool ring=mode==1;
        p.outStep=ring ? 0 : pitch;
        p.stride=ring ? pitch : 0;
        p.slots=ring ? slots : 0;
        p.position=ring ? offset : 0;
        for (uint i=0;i<slots*pitch;i++) out[i]=guard;
        auto packed=reinterpret_cast<uint4 *>(scratch);
        wm_projection_prepare_half<<<dim3((width+2047)/2048,batch),256>>>(packed,x,p);
        if (mode==2) {
            wm_projection_tile<Format><<<dim3((batch+63)/64,rows/64),32>>>(out,packed,w,p);
        } else {
            wm_launch_projection_half(nullptr,out,packed,w,p,ring ? 1 : count);
        }
        check(cudaDeviceSynchronize());
        for (uint slot=0;slot<slots;slot++) for (uint r=0;r<pitch;r++) {
            uint t=(slot+slots-p.position)%slots;
            float want=guard;
            if (t<batch && r<rows) {
                double sum=0;
                for (uint k=0;k<width;k++) sum+=a[t*width+k]*b[r*width+k];
                want=float(sum);
            }
            float got=out[slot*pitch+r];
            if (!(fabsf(want-got)<5e-5f)) {
                std::fprintf(stderr,"FP16 format=%d mode=%d slot=%u row=%u got=%.9g want=%.9g\n",
                             Format,mode,slot,r,got,want);
                std::exit(1);
            }
        }
    }
    std::printf("FP16 format=%d dense and wrapping projections pass\n",Format);
    // A partial final warp tile, a nonzero input offset and ring wrap
    // must all agree bitwise with one launch per token, including guards.
    wm_op op={};
    op.x=x; op.weight=w; op.out=out;
    for (bool ring : {false,true}) {
        p.outStep=ring ? 0 : pitch;
        p.stride=ring ? pitch : 0;
        p.slots=ring ? slots : 0;
        p.position=ring ? offset : 0;
        for (uint n : {2u,3u,4u,5u,6u,7u,8u,11u,16u}) {
            for (uint i=0;i<slots*pitch;i++) out[i]=guard;
            p.batch=1;
            for (uint t=0;t<n;t++) {
                p.first=2+t;
                wm_launch_projection_mv<Format>(nullptr,op,p);
            }
            check(cudaDeviceSynchronize());
            std::vector<float> ref(out,out+slots*pitch);
            for (uint i=0;i<slots*pitch;i++) out[i]=guard;
            p.first=2; p.batch=n;
            wm_launch_projection_mv<Format>(nullptr,op,p);
            check(cudaDeviceSynchronize());
            if (std::memcmp(ref.data(),out,ref.size()*sizeof(float))) {
                std::fprintf(stderr,"FP32 format=%d ring=%d batch=%u differs from decode\n",Format,ring,n);
                std::exit(1);
            }
        }
    }
    std::printf("FP32 format=%d dense and wrapping batches agree with decode\n",Format);
    check(cudaFree(scratch)); check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(out));
}

// Check both halves of the Qwen mixer tile and a partial final tile
// against separate projection and stream-mixing kernels.
template<int Format>
static void mixer() {
    constexpr uint width=256, hidden=2048, rows=4*hidden, batch=79, n=rows*width;
    constexpr uint codes=Format==1 ? n/2 : Format==8 ? n/4 : n/8;
    uint *w;
    float *low,*norm,*high,*ref,*out;
    check(cudaMallocManaged(&w,(codes+n/32)*sizeof(uint)));
    check(cudaMallocManaged(&low,batch*width*sizeof(float)));
    check(cudaMallocManaged(&norm,batch*rows*sizeof(float)));
    check(cudaMalloc(&high,batch*rows*sizeof(float)));
    check(cudaMallocManaged(&ref,batch*hidden*sizeof(float)));
    check(cudaMallocManaged(&out,batch*hidden*sizeof(float)));
    for (uint i=0;i<batch*width;i++) low[i]=float(rand()%2049-1024)/1024;
    for (uint i=0;i<batch*rows;i++) norm[i]=float(rand()%2049-1024)/1024;
    if (Format==1) {
        for (uint i=0;i<n;i++)
            reinterpret_cast<__nv_bfloat16 *>(w)[i]=__float2bfloat16_rn(float(rand()%129-64)/512);
    } else {
        for (uint i=0;i<codes;i++) w[i]=(uint(rand())<<16)^uint(rand());
        if (Format==4) {
            auto sf=reinterpret_cast<__nv_bfloat16 *>(w+codes);
            for (uint i=0;i<n/32;i++) {
                sf[2*i]=__float2bfloat16_rn(float(8+rand()%8)/768);
                sf[2*i+1]=__float2bfloat16_rn(-0.125f);
            }
        } else {
            float *scale=reinterpret_cast<float *>(w+codes);
            for (uint i=0;i<n/64;i++) {
                scale[i]=float(8+rand()%8)/12288;
                scale[i+n/64]=-0.125f;
            }
        }
    }
    wm_params p={};
    p.format=Format; p.elements=n; p.width=p.xStep=width; p.batch=batch; p.groups=p.outStep=rows;
    for (uint bits : {8u,4u}) {
        p.kvBits=bits;
        wm_launch_projection_tensor<Format>(nullptr,high,low,w,p,0);
        wm_params m={};
        m.width=m.outStep=hidden; m.stride=4; m.xStep=m.yStep=rows; m.groups=hidden/32; m.batch=batch;
        wm_residual_streams_mix<<<dim3(m.groups,batch),32>>>(ref,norm,high,nullptr,m,nullptr);
        wm_launch_projection_tensor_product<Format,2,false,true>(nullptr,dim3(hidden/32,(batch+63)/64),out,low,w,p,false,norm);
        check(cudaDeviceSynchronize());
        for (uint i=0;i<batch*hidden;i++) {
            if (out[i]!=ref[i] || !std::isfinite(ref[i])) {
                std::fprintf(stderr,"mixer format=%d KV%u token=%u channel=%u got=%g want=%g\n",
                             Format,bits,i/hidden,i%hidden,out[i],ref[i]);
                std::exit(1);
            }
        }
    }
    std::printf("Qwen mixer format=%d passes\n",Format);
    for (float *b : {low,norm,high,ref,out}) check(cudaFree(b));
    check(cudaFree(w));
}

// With a one-hot input, each dot product selects an exactly representable
// value. Compare the packed expert output against the ordinary one-row
// kernel before any down projection can hide a permutation or a bad lane.
template<int Format>
static void experts() {
    constexpr uint width=128, batch=WM_CUDA_MAX_BATCH, tiles=batch/16;
    constexpr uint count=width*width*(Format==WM_MXFP4 ? 1 : 2);
    constexpr uint codes=Format==1 ? count/2 : (Format==8 || Format==WM_MXFP8) ? count/4 : count/8;
    uint *w,*used;
    float *x,*y,*ref;
    uint4 *packed,*hidden;
    wm_tile *list;
    check(cudaMallocManaged(&w,(codes+count/32)*sizeof(uint)));
    check(cudaMallocManaged(&x,batch*width*sizeof(float)));
    check(cudaMallocManaged(&y,batch*2*sizeof(float)));
    check(cudaMallocManaged(&ref,batch*width*sizeof(float)));
    check(cudaMallocManaged(&hidden,batch*width*sizeof(float)));
    check(cudaMallocManaged(&used,sizeof(uint)));
    check(cudaMallocManaged(&list,tiles*sizeof(wm_tile)));
    check(cudaMalloc(&packed,batch*width*sizeof(float)));
    for (uint i=0;i<batch;i++) {
        y[i*2]=0;
        y[i*2+1]=1;
        for (uint c=0;c<width;c++) x[i*width+c]=float(c==(i*73)%width);
    }
    if (Format==1) {
        for (uint i=0;i<count;i++)
            reinterpret_cast<__nv_bfloat16 *>(w)[i]=__float2bfloat16_rn(float(rand()%127-63)/32);
    } else {
        for (uint i=0;i<codes;i++) w[i]=(uint(rand())<<16)^uint(rand());
        if (Format==WM_EXPERT_NVFP4) {
            for (uint i=0;i<count/64;i++) w[codes+i]=0x423f3832u;
            w[codes+count/64]=count;
            reinterpret_cast<float *>(w+codes+count/64)[1]=0.375f;
        } else if (Format==WM_MXFP4 || Format==WM_MXFP8) {
            if (Format==WM_MXFP8) for (uint i=0;i<codes;i++) w[i]&=0xbfbfbfbfu;
            for (uint i=0;i<count/128;i++) w[codes+i]=0x7c7e7d7fu;
        } else if (Format==4) {
            auto sf=reinterpret_cast<__nv_bfloat16 *>(w+codes);
            for (uint i=0;i<count/32;i++) {
                sf[2*i]=__float2bfloat16_rn(i%2 ? 0.25f : 0.5f);
                sf[2*i+1]=__float2bfloat16_rn(-2.f);
            }
        } else {
            float *scale=reinterpret_cast<float *>(w+codes);
            for (uint i=0;i<count/64;i++) {
                scale[i]=0.015625f;
                scale[i+count/64]=-2.f;
            }
        }
    }
    wm_params p={};
    p.width=p.xStep=p.outStep=p.stride=width; p.yStep=2; p.elements=count; p.format=Format;
    for (uint n : {1u,13u,19u,31u,37u,batch}) {
        p.batch=n;
        *used=0;
        uint nt=(n+15)/16;
        wm_experts_route_tiles<<<1,32>>>(used,list,y,n);
        wm_experts_pack_inputs<<<dim3((width+511)/512,n),128>>>(packed,x,p);
        constexpr uint Warps=wm_up_warps<Format>, Rows=Warps*(Format==WM_MXFP4 ? 16 : 8);
        wm_experts_tensor_bf16<true,Format><<<dim3(width/Rows,nt),dim3(32,Warps)>>>(
            (float *)hidden,packed,w,p,used,list);
        wm_experts_project_in<<<dim3(width,n),32>>>(ref,x,y,w,p,nullptr);
        check(cudaDeviceSynchronize());
        if (*used!=nt) {
            std::fprintf(stderr,"expected %u expert tiles, got %u\n",nt,*used);
            std::exit(1);
        }
        for (uint t=0;t<n;t++) for (uint c=0;c<width;c++) {
            uint j=(t/16)*width*4+(c/64)*256+(c/2%4)*64+(t%16)*4+c%64/16;
            auto pair=reinterpret_cast<__nv_bfloat16 *>(hidden+j)+(c/8%2)*2+c%2;
            float got=__bfloat162float(pair[0])+__bfloat162float(pair[4]);
            float want=ref[t*width+c];
            if (!(fabsf(got-want)<2e-5f*(1+fabsf(want)))) {
                std::fprintf(stderr,"expert format=%d n=%u token=%u channel=%u got=%g want=%g\n",
                             Format,n,t,c,got,want);
                std::exit(1);
            }
        }
    }
    std::printf("expert packing format=%d passes\n",Format);
    check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(y)); check(cudaFree(used));
    check(cudaFree(ref)); check(cudaFree(packed)); check(cudaFree(hidden)); check(cudaFree(list));
}

// Check the INT8 MMA reconstruction with an odd number of 256-wide
// groups. Include a zero row, the largest signed group sums and padded
// input/output pitches. A given row must give identical bits when used
// as a standalone prediction or as part of a verification batch.
static void museInt24() {
    constexpr uint width=9*256, rows=512, xp=width+4, pitch=rows+8, count=rows*width;
    uint *w;
    float *x,*out,*ref;
    wm_s24_block *scratch;
    check(cudaMallocManaged(&w,(count/8+count/256)*sizeof(uint)));
    check(cudaMallocManaged(&x,xp*16*sizeof(float)));
    check(cudaMallocManaged(&out,pitch*16*sizeof(float)));
    check(cudaMallocManaged(&ref,pitch*16*sizeof(float)));
    check(cudaMalloc(&scratch,2*(width/256)*sizeof(wm_s24_block)));
    for (uint i=0;i<count/8;i++) w[i]=uint(rand())^(uint(rand())<<16);
    auto meta=reinterpret_cast<__half *>(w+count/8);
    for (uint i=0;i<count/256;i++) {
        meta[i*2]=__float2half(float(1+rand()%32)/1024);
        meta[i*2+1]=__float2half(-float(36+rand()%53)/8);
    }
    for (uint t=0;t<16;t++) for (uint i=0;i<width;i++) {
        float v=float(rand()%10001-5000)/5000;
        if (t<3) v=t==0 ? 0.f : t==1 ? 3.f : -3.f;
        x[t*xp+i]=v;
    }
    wm_params p={};
    p.format=WM_FRACTIONAL; p.elements=count; p.groups=rows; p.width=width;
    p.xStep=xp; p.outStep=pitch; p.batch=16;
    wm_op op={};
    op.weight=w; op.x=x; op.out=ref;
    wm_launch_projection_mv<WM_FRACTIONAL>(nullptr,op,p);
    op.out=out;
    wm_launch_projection_muse_int24(nullptr,op,p,scratch);
    check(cudaDeviceSynchronize());
    double err=0, energy=0;
    for (uint t=0;t<16;t++) for (uint r=0;r<rows;r++) {
        uint i=t*pitch+r;
        double sum=0;
        for (uint j=0;j<width;j++) {
            uint a=r*width+j, q=(w[a/8]>>(4*(a%8)))&15u;
            double scale=__half2float(meta[a/256*2]), bias=__half2float(meta[a/256*2+1]);
            sum+=x[t*xp+j]*(q+bias)*scale;
        }
        double diff=double(out[i])-sum, base=double(ref[i])-sum;
        err+=diff*diff+base*base;
        energy+=sum*sum;
        if (!t && out[i]!=0) std::exit(1);
    }
    double rel=std::sqrt(err/energy);
    if (!(rel<1e-5)) {
        std::fprintf(stderr,"Muse INT24 relative error %g\n",rel);
        std::exit(1);
    }
    op.out=ref;
    for (uint n : {1u,3u,7u,8u,9u,15u,16u}) {
        p.first=16-n; p.batch=n; p.outStep=n==1 ? 0 : pitch;
        check(cudaMemset(ref,0,16*pitch*sizeof(float)));
        wm_launch_projection_muse_int24(nullptr,op,p,scratch);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<n;t++) {
            if (std::memcmp(ref+t*pitch,out+(t+p.first)*pitch,rows*sizeof(float))) {
                std::fprintf(stderr,"Muse INT24 batch %u row %u differs\n",n,t);
                std::exit(1);
            }
        }
    }
    std::printf("Muse INT24 relative error %g, all batch shapes agree\n",rel);
    check(cudaFree(scratch)); check(cudaFree(w));
    for (auto b : {x,out,ref}) check(cudaFree(b));
}

// Exercise both convolution strides across tile boundaries, including
// all three possible offsets into the nine-slot lexical history.
template<uint Stride>
static void convolution() {
    constexpr uint width=131, rows=47, state=rows*width, count=state+3*Stride*width;
    auto buffer=[](uint n) {
        float *data;
        check(cudaMallocManaged(&data,n*sizeof(float)));
        for (uint i=0;i<n;i++) data[i]=float(rand()%16381-8190)/8191;
        return data;
    };
    auto x=buffer(state), taps=buffer(4*width), ref=buffer(count), out=buffer(count);
    std::memcpy(ref,out,count*sizeof(float));
    wm_params p={};
    p.groups=32; p.width=p.xStep=p.outStep=width; p.stride=Stride; p.state=state;
    wm_op op={};
    op.out=out; op.x=x;
    for (uint n : {24u,25u,25u,26u,rows}) {
        p.batch=n;
        wm_convolution_causal<<<32,32>>>(ref,x,taps,nullptr,p,nullptr);
        dim3 grid((width+127)/128,wm_conv_tiles(&op,p));
        wm_convolution_causal_strip<Stride><<<grid,128>>>(out,x,taps,p);
        check(cudaDeviceSynchronize());
        if (std::memcmp(out,ref,count*sizeof(float))) {
            std::fprintf(stderr,"convolution stride %u differs at position %u batch %u\n",Stride,p.position,n);
            std::exit(1);
        }
        p.position+=n;
    }
    for (auto v : {x,taps,ref,out}) check(cudaFree(v));
}

static float *buffer(uint n) {
    float *data;
    check(cudaMallocManaged(&data,n*sizeof(float)));
    for (uint i=0;i<n;i++) data[i]=float(rand()%4095-2047)/2048;
    return data;
}

// The second reader must see the updated residual, with its own gains.
static void mistralResidual() {
    constexpr uint width=3072, streams=3, pitch=streams*width, n=33;
    auto x=buffer(n*width), gain=buffer(width), read=buffer(2*streams);
    auto write=buffer(streams), retain=buffer(streams);
    auto ref=buffer(n*pitch), residual=buffer(n*pitch);
    auto want=buffer(n*width), out=buffer(n*width);
    std::memcpy(residual,ref,n*pitch*sizeof(float));
    wm_op ops[3]={};
    auto &w=ops[0], &r=ops[1], &norm=ops[2];
    w.kind=RESIDUAL_MISTRAL_WRITE; w.groups=streams; w.out=residual; w.x=x;
    w.params.xStep=w.params.width=width; w.params.outStep=pitch;
    r.kind=RESIDUAL_MISTRAL_READ; r.groups=1; r.out=out; r.x=residual;
    r.params.outStep=r.params.width=width; r.params.xStep=pitch; r.params.stride=streams;
    norm.kind=NORMALIZATION_RMS; norm.groups=1; norm.x=norm.out=out;
    norm.params.width=norm.params.xStep=norm.params.outStep=width;
    norm.params.eps=1.e-5f; norm.params.headsPerKV=2;
    if (wm_mistral_residual(ops,3)!=3 || wm_mistral_residual(ops+1,2)!=2 ||
        wm_mistral_residual(ops,2)) std::exit(1);
    norm.out=want;
    if (wm_mistral_residual(ops,3)) std::exit(1);
    norm.out=out;
    norm.output=1;
    if (wm_mistral_residual(ops+1,2)) std::exit(1);
    norm.output=0;
    wm_residual_mistral_write<<<dim3(streams,n),256>>>(ref,x,write,(const uint *)retain,w.params,nullptr);
    for (uint j=0;j<2;j++) {
        auto g=read+j*streams;
        wm_residual_mistral_read<<<dim3(1,n),256>>>(want,ref,g,nullptr,r.params,nullptr);
        wm_normalization_rms_wide<width><<<n,256>>>(want,want,gain,norm.params);
        if (!j)
            wm_residual_mistral_norm<true><<<n,256>>>(residual,x,write,retain,g,out,gain,norm.params.eps);
        else
            wm_residual_mistral_norm<false><<<n,256>>>(residual,nullptr,nullptr,nullptr,g,out,gain,norm.params.eps);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref,residual,n*pitch*sizeof(float)) || std::memcmp(want,out,n*width*sizeof(float))) {
            std::fprintf(stderr,"Mistral residual or normalized reader %u differs\n",j);
            std::exit(1);
        }
    }
    for (auto v : {x,gain,read,write,retain,ref,residual,want,out}) check(cudaFree(v));
    std::printf("Mistral residual update and both normalized readers pass\n");
}

// Check both block layouts and the fused projection back into the same
// gate buffer. All three outputs must agree exactly.
static void injectDecode() {
    constexpr uint width=2048, streams=4, rows=15, pitch=streams*width;
    wm_params p={};
    p.outStep=pitch; p.xStep=width; p.yStep=streams; p.eps=1.e-6f;
    auto x=buffer(rows*width), gates=buffer(rows*streams), gain=buffer(pitch);
    auto residual=buffer(rows*pitch), reference=buffer(rows*pitch);
    auto norm=buffer(rows*pitch), expected=buffer(rows*pitch);
    auto next=buffer(rows*streams), fused=buffer(rows*pitch);
    uint *weights;
    check(cudaMallocManaged(&weights,pitch*streams*sizeof(__nv_bfloat16)));
    for (uint i=0;i<pitch*streams;i++)
        reinterpret_cast<__nv_bfloat16 *>(weights)[i]=__float2bfloat16_rn(float(rand()%4095-2047)/2048);
    wm_params q={};
    q.format=1; q.width=q.xStep=pitch; q.outStep=q.groups=streams; q.elements=pitch*streams;
    for (uint n : {1u,3u,rows}) {
        p.batch=q.batch=n;
        size_t bytes=n*pitch*sizeof(float);
        std::memcpy(reference,residual,bytes);
        std::memcpy(fused,residual,bytes);
        wm_residual_streams_inject_rms<false><<<n,dim3(32,4)>>>(reference,x,gates,expected,gain,p);
        wm_projection_dense<<<dim3(streams,n),32>>>(next,expected,nullptr,weights,q,nullptr);
        wm_residual_streams_inject_decode<<<dim3(n,4),256>>>(residual,x,gates,norm,gain,p);
        check(cudaDeviceSynchronize());
        if (std::memcmp(reference,residual,bytes) || std::memcmp(expected,norm,bytes)) {
            std::fprintf(stderr,"residual or normalization differs for batch %u\n",n);
            std::exit(1);
        }
        wm_residual_streams_inject_rms<true><<<n,dim3(32,4)>>>(fused,x,gates,norm,gain,p,weights,gates);
        check(cudaDeviceSynchronize());
        if (std::memcmp(reference,fused,bytes) || std::memcmp(expected,norm,bytes) ||
            std::memcmp(next,gates,n*streams*sizeof(float))) {
            std::fprintf(stderr,"fused gate differs for batch %u\n",n);
            std::exit(1);
        }
    }
    check(cudaFree(weights));
    for (auto v : {x,gates,gain,residual,reference,norm,expected,next,fused}) check(cudaFree(v));
    std::printf("Qwen residual update and normalization pass\n");
}

int main() {
    convolution<1>();
    convolution<3>();
    injectDecode();
    mistralResidual();
    normalization<3072>();
    normalization<6656>();
    cudaFuncAttributes attr={};
    check(cudaFuncGetAttributes(&attr,wm_projection_dense_tensor<WM_FRACTIONAL,2,true>));
    if (attr.binaryVersion<80 || attr.ptxVersion<80) return 0;
    bf16Projections();
    museInt24();
    packedRows();
    project<WM_FRACTIONAL>();
    project<WM_NVFP4>();
    project<4>();
    project<8>();
    mixer<1>();
    mixer<4>();
    mixer<8>();
    experts<1>();
    experts<4>();
    experts<8>();
    experts<WM_MXFP4>();
    experts<WM_EXPERT_NVFP4>();
    experts<WM_MXFP8>();
}
