// Compile with the SM12x target used by scripts/build.sh.
// Compare native FP4 MMA with scalar E2M1 dots for the exact same inputs.
#include "../internal/kernels/common/params.h"
#include "../internal/kernels/portable.h"
#include "../internal/kernels/projection/nvfp4.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}

static float unpack(const unsigned char *buf, int i, int count) {
    constexpr float levels[8]={0,0.5f,1,1.5f,2,3,4,6};
    uint q=(buf[i/2]>>(4*(i%2)))&15u;
    __nv_fp8_e4m3 sf;
    sf.__x=buf[count/2+i/16];
    return (q&8 ? -1.0f : 1.0f)*levels[q&7]*float(sf);
}
int main() {
    constexpr int rows=128, width=768, batch=131;
    unsigned char *w,*a;
    float *x,*out;
    check(cudaMallocManaged(&w,rows*width/16*9+8));
    check(cudaMallocManaged(&a,batch*width/16*9));
    check(cudaMallocManaged(&x,batch*width*sizeof(float)));
    check(cudaMallocManaged(&out,batch*rows*sizeof(float)));
    float *global=reinterpret_cast<float *>(w+rows*width/16*9);
    global[0]=0.125f;
    global[1]=0.015625f;
    for (int i=0;i<rows*width/2;i++) w[i]=rand()%256;
    for (int i=0;i<rows*width/16;i++) w[rows*width/2+i]=32+rand()%48;
    for (int i=0;i<batch*width;i++) x[i]=i<16 ? 0.0f : float(rand()%257-128)/32;
    // This block distinguishes a rounded reciprocal from division.
    int midpoint=40*width;
    for (int j=0;j<16;j++) x[midpoint+j]=0.f;
    x[midpoint]=2.8125f;
    x[midpoint+1]=-2.34375f;
    struct Trial { int n; bool verify; };
    Trial trials[]={{1,false},{7,false},{16,false},{32,false},{37,false},{48,false},{64,false},
                    {65,false},{128,false},{batch,false},{2,true},{3,true},{4,true},{7,true},
                    {8,true},{15,true},{16,true}};
    for (auto trial : trials) {
        int n=trial.n;
        wm_params p={};
        p.elements=rows*width; p.batch=n; p.xStep=p.width=width; p.outStep=rows;
        wm_projection_pack_fp4<<<dim3((width+511)/512,n),128>>>((uint*)a,x,(uint*)w,p);
        if (trial.verify)
            wm_projection_nvfp4_dot<4><<<dim3(rows/4,(n+3)/4),dim3(32,4)>>>(out,(uint*)a,(uint*)w,p);
        else if (n==1)
            wm_projection_nvfp4_dot<1><<<rows/4,dim3(32,4)>>>(out,(uint*)a,(uint*)w,p);
        else if (n<=8)
            wm_projection_dense_nvfp4<1><<<rows/64,dim3(32,4)>>>(out,(uint*)a,(uint*)w,p);
        else if (n>=48)
            wm_projection_nvfp4_tile<<<dim3((n+63)/64,rows/128),256>>>(out,(uint*)a,(uint*)w,p);
        else
            wm_projection_dense_nvfp4<4><<<dim3(rows/64,(n+31)/32),dim3(32,4)>>>(out,(uint*)a,(uint*)w,p);
        check(cudaDeviceSynchronize());
        if (n>40 && unpack(a,midpoint+1,n*width)*global[1]!=-2.8125f) {
            std::fprintf(stderr,"calibrated midpoint changed\n");
            return 1;
        }
        for (int i=0;i<n*width;i+=16) {
            float peak=0;
            for (int j=0;j<16;j++) peak=fmaxf(peak,fabsf(x[i+j]));
            __nv_fp8_e4m3 sf(peak/(6.0f*global[1]));
            if (sf.__x!=a[n*width/2+i/16]) return 1;
            float scale=float(sf)*global[1];
            // The activation quantizer rounds the reciprocal first. In
            // particular, -2.34375 with scale 0.46875 rounds below -5.
            float inv=scale ? 1.0f/scale : 0.0f;
            for (int j=0;j<16;j++) {
                __nv_fp4_e2m1 code(x[i+j]*inv);
                float want=float(code)*scale;
                float got=unpack(a,i+j,n*width)*global[1];
                if (want!=got) {
                    std::fprintf(stderr,"bad activation at %d: %g vs %g\n",i+j,got,want);
                    return 1;
                }
            }
        }
        for (int t=0;t<n;t++) for (int row=0;row<rows;row++) {
            double sum=0;
            for (int i=0;i<width;i++)
                sum+=unpack(a,t*width+i,n*width)*unpack(w,row*width+i,rows*width);
            float want=float(sum*global[0]*global[1]);
            float got=out[t*rows+row];
            if (!(fabsf(want-got)<0.002f)) {
                std::fprintf(stderr,"batch=%d row=%d token=%d got %g want %g\n",n,row,t,got,want);
                return 1;
            }
        }
        std::printf("native NVFP4 %s batch=%d passes\n",trial.verify ? "verify" : "project",n);
    }
    check(cudaFree(out)); check(cudaFree(x)); check(cudaFree(a)); check(cudaFree(w));
}
