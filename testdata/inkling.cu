// Check the checkpoint's dynamic activation scales and native SM12x
// Tensor Core fragment layout against independent host computations.
#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "../internal/gpu/gpu.h"
#include "../internal/kernels/portable.h"
#include "../internal/kernels/experts/route.cuh"
#include "../internal/kernels/normalization/inkling.cuh"
#include "../internal/kernels/residual/inkling.cuh"
#include "../internal/kernels/convolution/inkling.cuh"
#include "../internal/kernels/attention/inkling.cuh"
#include "../internal/kernels/projection/inkling.cuh"
#include "../internal/kernels/experts/inkling.cuh"
#include "../internal/kernels/draft/dspark.cuh"
#include "../internal/kernels/experts/inkling_fp4.cuh"
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t rc) {
    if (rc==cudaSuccess) return;
    std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(rc));
    std::exit(1);
}

static float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

static float decode4(uint bits) {
    constexpr float levels[8]={0,.5f,1,1.5f,2,3,4,6};
    return (bits&8 ? -1.f : 1.f)*levels[bits&7];
}

static float decode8(uint bits) {
    __nv_fp8_e4m3 v;
    v.__x=bits;
    return float(v);
}

static float unpack(const unsigned char *a,uint index,uint count,bool nv) {
    if (nv) return decode4(a[index/2]>>(4*(index%2)))*decode8(a[count/2+index/16]);
    return std::ldexp(decode8(a[index]),int(a[count+index/32])-127);
}

template<bool NV>
static void activations() {
    constexpr uint width=2304,rows=9,group=NV ? 16 : 32;
    float *x;
    unsigned char *a;
    check(cudaMallocManaged(&x,rows*width*sizeof(float)));
    check(cudaMallocManaged(&a,rows*width*2));
    for (uint i=0;i<rows*width;i++) {
        x[i]=i<width+32 ? 0.f : float(rand()%8193-4096)*(i/width)/2048.f;
    }
    wm_experts_inkling_pack<NV><<<rows,256>>>((uint *)a,x,width,width,rows);
    check(cudaDeviceSynchronize());
    int picked4=0,picked6=0;
    for (uint t=0;t<rows;t++) {
        float largest=0;
        for (uint i=0;i<width;i++) largest=fmaxf(largest,fabsf(bf(x[t*width+i])));
        float outer=largest*(1.f/1536.f);
        if (NV && reinterpret_cast<float *>(a+rows*width/16*9)[t]!=outer) std::exit(1);
        for (uint i=0;i<width;i+=group) {
            uint start=t*width+i;
            float peak=0;
            for (uint j=0;j<group;j++) peak=fmaxf(peak,fabsf(bf(x[start+j])));
            float want[group]={};
            if (NV) {
                float enc=largest ? 1536.f/largest : 0.f;
                float best=INFINITY;
                int choice=0;
                for (int bound : {6,4}) {
                    __nv_fp8_e4m3 sf(peak*(enc*(1.f/float(bound))));
                    float scale=float(sf);
                    float inv=scale ? 1.f/(scale*(1.f/enc)) : 0.f;
                    float recon[16],error[16];
                    for (uint j=0;j<16;j++) {
                        float value=bf(x[start+j]);
                        __nv_fp4_e2m1 code(value*inv);
                        recon[j]=float(code)*scale;
                        volatile float roundTrip=recon[j]*outer;
                        error[j]=fabsf(roundTrip-value);
                    }
                    for (uint step=1;step<16;step*=2)
                        for (uint j=0;j<16;j+=2*step) error[j]+=error[j+step];
                    if (error[0]<best) {
                        choice=bound;
                        best=error[0];
                        for (uint j=0;j<16;j++) want[j]=recon[j];
                    }
                }
                if (choice==4) picked4++;
                if (choice==6) picked6++;
            } else {
                float scale=peak>0 ? exp2f(ceilf(log2f(peak/448.f))) : 0x1p-127f;
                for (uint j=0;j<32;j++) {
                    __nv_fp8_e4m3 code(bf(x[start+j])/scale);
                    want[j]=float(code)*scale;
                }
            }
            for (uint j=0;j<group;j++) {
                float got=unpack(a,start+j,rows*width,NV);
                if (got!=want[j]) {
                    std::fprintf(stderr,"activation nv=%d index=%d got=%g want=%g\n",NV,start+j,got,want[j]);
                    std::exit(1);
                }
            }
        }
    }
    if (NV && (!picked4 || !picked6)) std::exit(1);
    check(cudaFree(x)); check(cudaFree(a));
    std::printf("Inkling %s activation scales pass\n",NV ? "NVFP4" : "MXFP8");
}

template<bool NV,bool Up>
static void projection() {
    constexpr uint width=128,channels=128,top=2,experts=3,batch=37,slots=batch*top;
    constexpr uint rows=Up ? batch : slots, parts=Up ? 2 : 1;
    constexpr uint count=experts*channels*parts*width, nt=experts+slots/16;
    unsigned char *w,*a;
    float *x,*y,*out;
    uint *used;
    wm_tile *tiles;
    check(cudaMallocManaged(&x,rows*width*sizeof(float)));
    check(cudaMallocManaged(&y,slots*2*sizeof(float)));
    check(cudaMallocManaged(&out,slots*channels*sizeof(float)));
    check(cudaMallocManaged(&a,rows*width*2));
    check(cudaMallocManaged(&w,count*2));
    check(cudaMallocManaged(&used,sizeof(uint)));
    check(cudaMallocManaged(&tiles,nt*sizeof(wm_tile)));
    for (uint t=0;t<rows;t++) {
        for (uint j=0;j<width;j++) x[t*width+j]=(j==t*37%width) ? (int(t%7)-3)*.25f : 0.f;
    }
    for (uint slot=0;slot<slots;slot++) {
        y[slot*2]=slot%2 ? 1+(slot/2)%2 : 0;
        y[slot*2+1]=slot%2 ? 0.75f : 1.25f;
    }
    for (uint i=0;i<count/(NV ? 2 : 1);i++) w[i]=NV ? rand()%256 : (rand()%256)&0xbfu;
    for (uint i=0;i<count/(NV ? 16 : 32);i++) w[count/(NV ? 2 : 1)+i]=(NV ? 45 : 123)+(rand()%8);
    float *meta=reinterpret_cast<float *>(w+count/16*9);
    if (NV) for (uint e=0;e<experts;e++) meta[1+e]=0.125f*(e+1);
    wm_params p={};
    p.elements=count; p.stride=channels; p.batch=batch; p.width=width;
    *used=0;
    wm_experts_route_tiles<<<experts,32>>>(used,tiles,y,slots);
    wm_experts_inkling_pack<NV><<<rows,256>>>((uint *)a,x,width,width,rows);
    for (bool grouped : {false,true}) {
        check(cudaMemset(out,0xff,slots*channels*sizeof(float)));
        dim3 grid(channels/(Up ? 32 : 64),grouped ? nt : slots);
        if (grouped) wm_experts_inkling_mma<NV,Up,true><<<grid,dim3(32,4)>>>(out,(uint*)a,(uint*)w,y,p,top,rows,used,tiles);
        else wm_experts_inkling_mma<NV,Up,false><<<grid,dim3(32,4)>>>(out,(uint*)a,(uint*)w,y,p,top,rows,used,tiles);
        check(cudaDeviceSynchronize());
        for (uint slot=0;slot<slots;slot++) {
            uint expert=uint(y[2*slot]), t=Up ? slot/top : slot;
            float scale=NV ? meta[expert+1]*reinterpret_cast<float *>(a+rows*width/16*9)[t] : 1.f;
            for (uint j=0;j<channels;j++) {
                float v[2]={};
                for (uint pair=0;pair<parts;pair++) {
                    uint row=(expert*channels+j)*parts+pair;
                    uint k=t*37%width;
                    v[pair]=bf(unpack(w,row*width+k,count,NV)*unpack(a,t*width+k,rows*width,NV)*scale);
                }
                float want=v[0];
                if (Up) want=4.f*tanhf(v[0]/4.f)/(1.f+expf(-v[0]))*(25.f*tanhf(v[1]/25.f))*y[2*slot+1];
                float got=out[slot*channels+j];
                if (!(fabsf(got-want)<2e-5f)) {
                    std::fprintf(stderr,"nv=%d up=%d grouped=%d slot=%d j=%d got=%g want=%g\n",NV,Up,grouped,slot,j,got,want);
                    std::exit(1);
                }
            }
        }
    }
    check(cudaFree(w)); check(cudaFree(a)); check(cudaFree(x)); check(cudaFree(y));
    check(cudaFree(out)); check(cudaFree(used)); check(cudaFree(tiles));
    std::printf("Inkling %s %s passes\n",NV ? "NVFP4" : "MXFP8",Up ? "gate/up" : "down");
}

int main() {
    activations<true>();
    activations<false>();
    projection<true,true>();
    projection<true,false>();
    projection<false,true>();
    projection<false,false>();
}
