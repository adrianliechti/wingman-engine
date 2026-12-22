// FP16 operands are temporary. Keep the model's persistent KV storage
// unchanged and accumulate the scores and output vectors in FP32.
#include <cuda_fp16.h>

__device__ __forceinline__ uint wm_half_pair(float a,float b) {
    __half2 v=__floats2half2_rn(a,b);
    uint bits;
    memcpy(&bits,&v,sizeof(bits));
    return bits;
}
__device__ __forceinline__ uint2 wm_half_quad(const float *x) {
    float4 v=*reinterpret_cast<const float4 *>(x);
    return make_uint2(wm_half_pair(v.x,v.y),wm_half_pair(v.z,v.w));
}
__device__ __forceinline__ uint wm_transpose_half(uint x) {
#if __CUDA_ARCH__ >= 800 && CUDART_VERSION >= 12000
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(x) : "r"(x));
#endif
    return x;
}
__device__ __forceinline__ void wm_half_mma(float *f,uint2 a,uint2 b,uint2 x) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3])
        : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(x.x),"r"(x.y));
#endif
}

// Each key remains individually addressable, including in a wrapped KV
// cache. The persistent keys and values keep their original precision.
template<uint D>
__global__ void wm_attention_flash_pack(uint2 *packed,const float *keys,const float *values,
                              wm_params p,uint first,uint count) {
    uint i=blockIdx.x*blockDim.x+threadIdx.x;
    uint k=i/(D/4), d=i%(D/4), h=blockIdx.y;
    if (k>=count) return;
    uint offset=wm_slot(first+k,p)*p.stride+h*D;
    packed+=(h*count+k)*(D/2)+d;
    packed[0]=wm_half_quad(keys+offset+4*d);
    values+=offset+(d/4)*16+(d%4)*2;
    uint a=wm_half_pair(values[0],values[1]), b=wm_half_pair(values[8],values[9]);
    packed[D/4]=make_uint2(a,b);
}

struct wm_relative {
    const float *query,*sink,*projection;
    uint extent;
};

// One warp computes eight queries sharing a KV head. For the usual
// GQA layouts these are eight heads at one position. Jina and Inkling
// group eight positions of one head. Only Inkling uses a bias and sink.
template<uint D,uint Selection,bool Relative=false,bool TimeTile=Relative>
__global__ void wm_attention_flash(float *out,const float *q,const uint2 *packed,
                          const float *list,wm_params p,uint first,uint size,uint step,
                          wm_relative relative={}) {
    uint t=(blockIdx.x*blockDim.y+threadIdx.y)*(TimeTile ? 8 : 1);
    if (t>=p.batch) return;
    uint lane=threadIdx.x, g=lane/4, l=lane%4;
    uint h=blockIdx.y*(TimeTile ? 1 : 8);
    uint token=TimeTile ? min(t+g,p.batch-1) : t;
    q+=token*p.xStep+(TimeTile ? h : h+g)*D+4*l;
    packed+=(h/p.headsPerKV)*size*(D/2)+l;
    uint end=p.position+t+1;
    // A selected row starts at its absolute key position. For a
    // sliding window without a selector the row follows the KV ring.
    uint count=p.window ? min(end,p.window) : end;
    if (TimeTile) {
        // Include the union of the eight causal windows. The boundary
        // lanes mask future positions and evicted keys independently.
        uint extra=min(7u,p.batch-t-1);
        end+=extra;
        count+=extra;
    }
    if (Selection==WM_BLOCK_MASK && end>WM_QWEN_BUDGET) count=WM_QWEN_BUDGET+end%4;
    if (Selection) list+=t*p.wStep;
    uint2 query[D/16];
    #pragma unroll
    for (uint j=0;j<D/16;j++) query[j]=wm_half_quad(q+j*16);
    float acc[D/16][4]={}, peak[2]={-3.4028234e38f,-3.4028234e38f}, sum[2]={};
    float features[2][16];
    if (Relative) {
        #pragma unroll
        for (uint u=0;u<2;u++) {
            uint row=min(t+2*l+u,p.batch-1)*p.groups+h;
            peak[u]=relative.sink[row];
            sum[u]=g==0 ? 1.f : 0.f;
            #pragma unroll
            for (int i=0;i<16;i++) features[u][i]=relative.query[row*16+i];
        }
    }
    #pragma unroll 1
    for (uint base=0;base<count;base+=32) {
        // The final tile reuses the last legal address. Its inactive
        // lanes participate in the matrix instructions with zero mass.
        uint idx[4];
        #pragma unroll
        for (uint i=0;i<4;i++) {
            uint k=min(base+8*i+g,count-1);
            uint row=k+end-count;
            if (Selection==WM_BLOCK_MASK && count<end) row=uint(list[k/4])+k%4;
            if (Selection==WM_SELECTED_KEYS && count<end) row=uint(list[k]);
            idx[i]=(row-first)*(D/2);
        }
        float dot[2][4]={};
        #pragma unroll
        for (uint j=0;j<D/16;j++) {
            #pragma unroll
            for (uint i=0;i<2;i++) {
                wm_half_mma(dot[i],packed[idx[2*i]+4*j],packed[idx[2*i+1]+4*j],query[j]);
            }
        }
        // Rescale the previous numerator and denominator together when
        // a tile changes the softmax maximum for a query head.
        #pragma unroll
        for (uint u=0;u<2;u++) {
            float m=peak[u];
            #pragma unroll
            for (uint i=0;i<4;i++) {
                float &s=dot[i/2][(i%2)*2+u];
                uint key=base+8*i+g;
                s*=D==256 ? 0.0625f : 0.08838834764831845f;
                bool visible=key<count;
                if (TimeTile) {
                    uint pos=p.position+min(t+2*l+u,p.batch-1);
                    uint lag=pos-(end-count+key);
                    visible=visible && lag<(p.window ? p.window : pos+1);
                    if (Relative && lag<relative.extent) {
                        float bias=0;
                        #pragma unroll
                        for (int j=0;j<16;j++) bias+=features[u][j]*relative.projection[j*relative.extent+lag];
                        s+=bias;
                    }
                }
                if (!visible) s=-3.4028234e38f;
                m=fmaxf(m,s);
            }
            #pragma unroll
            for (uint j=4;j<=16;j*=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
            float scale=__expf(peak[u]-m);
            sum[u]*=scale;
            peak[u]=m;
            #pragma unroll
            for (uint j=0;j<D/16;j++) {
                acc[j][u]*=scale;
                acc[j][u+2]*=scale;
            }
            #pragma unroll
            for (uint i=0;i<4;i++) {
                float &s=dot[i/2][(i%2)*2+u];
                s=__expf(s-m);
                sum[u]+=s;
            }
        }
        #pragma unroll
        for (uint i=0;i<2;i++) {
            float *d=dot[i];
            uint2 prob=make_uint2(wm_transpose_half(wm_half_pair(d[0],d[1])),
                                  wm_transpose_half(wm_half_pair(d[2],d[3])));
            #pragma unroll
            for (uint j=0;j<D/16;j++) {
                uint2 a=packed[idx[2*i]+D/4+j*4],b=packed[idx[2*i+1]+D/4+j*4];
                uint2 v=make_uint2(wm_transpose_half(a.x),wm_transpose_half(b.x));
                uint2 w=make_uint2(wm_transpose_half(a.y),wm_transpose_half(b.y));
                wm_half_mma(acc[j],v,w,prob);
            }
        }
    }
    #pragma unroll
    for (uint u=0;u<2;u++) {
        float den=sum[u];
        #pragma unroll
        for (uint i=4;i<=16;i*=2) den+=__shfl_xor_sync(0xffffffff,den,i);
        float inv=1.0f/den;
        if (TimeTile && t+2*l+u>=p.batch) continue;
        float *dest=out+(TimeTile ? (t+2*l+u)*step+h*D : t*step+(h+2*l+u)*D)+g;
        #pragma unroll
        for (uint j=0;j<D/16;j++) {
            dest[j*16]=acc[j][u]*inv;
            dest[j*16+8]=acc[j][u+2]*inv;
        }
    }
}
