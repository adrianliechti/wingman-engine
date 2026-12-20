// A 2304-wide Inkling residual gives each of 256 threads nine channels.
// Use one block per token, preserving the same reduction for verification.
template<bool Maximum=false>
__device__ __forceinline__ float wm_ink_reduce(float value,float *shared) {
    const uint lane=threadIdx.x%32, warp=threadIdx.x/32;
    value=Maximum ? wm_max(value) : wm_sum(value);
    if (lane==0) shared[warp]=value;
    __syncthreads();
    value=lane<8 ? shared[lane] : (Maximum ? -3.4028234e38f : 0.f);
    return Maximum ? wm_max(value) : wm_sum(value);
}

template<int Mode>
__global__ void wm_ink_norm(float *out,const float *x,const float *y,wm_params p) {
    __shared__ float partial[8];
    const uint t=p.first+blockIdx.x, side=blockIdx.y;
    x=side ? y+t*p.yStep : x+t*p.xStep;
    out+=t*p.outStep+(Mode==IK_PUSH ? p.stride : side)*2304;
    float v[9],ss=0;
    #pragma unroll
    for (int i=0;i<9;i++) {
        float a=x[threadIdx.x+i*256];
        v[i]=a;
        ss+=a*a;
    }
    float gain=1.f/sqrtf(wm_ink_reduce(ss,partial)/2304.f+p.eps);
    #pragma unroll
    for (int i=0;i<9;i++) {
        uint j=threadIdx.x+i*256;
        out[j]=v[i]*gain*(Mode==Q_RMS ? y[j] : 1.f);
    }
}

// The same query is used for all tokens. Load each bank channel once
// and keep it in registers until the per-depth coefficients are ready.
template<int Depth>
__global__ void wm_ink_depth(float *out,const float *bank,const float *query,wm_params p) {
    __shared__ float partial[Depth][8];
    uint t=p.first+blockIdx.x, tid=threadIdx.x;
    bank+=t*p.xStep;
    query+=p.headsPerKV*2304;
    out+=t*p.outStep;
    float values[Depth][9],weights[Depth]={};
    #pragma unroll
    for (int i=0;i<9;i++) {
        float q=query[tid+i*256];
        #pragma unroll
        for (int j=0;j<Depth;j++) {
            float a=bank[j*2304+tid+i*256];
            values[j][i]=a;
            weights[j]+=a*q;
        }
    }
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        float v=wm_sum(weights[j]);
        if (!(tid%32)) partial[j][tid/32]=v;
    }
    __syncthreads();
    float peak=-3.4028234e38f,den=0;
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        float v=tid%32<8 ? partial[j][tid%32] : 0.f;
        weights[j]=wm_sum(v)*(1.f/48.f);
        peak=fmaxf(peak,weights[j]);
    }
    #pragma unroll
    for (int j=0;j<Depth;j++) {
        weights[j]=expf(weights[j]-peak);
        den+=weights[j];
    }
    #pragma unroll
    for (int i=0;i<9;i++) {
        float v=0;
        #pragma unroll
        for (int j=0;j<Depth;j++) v+=values[j][i]*(weights[j]/den);
        out[tid+i*256]=v;
    }
}

// Only the first three rows can read the preceding batch. One thread
// owns those rows and the ring update for a channel. Later rows use the
// contiguous input and can all start independently.
__global__ void wm_ink_conv(float *out,const float *x,const float *taps,const float *dynamic,wm_params p) {
    uint i=blockIdx.x*128+threadIdx.x;
    if (i>=p.width) return;
    float *ring=out+p.state;
    uint first=blockIdx.y ? blockIdx.y+2 : 0;
    uint end=blockIdx.y ? first+1 : 3;
    for (uint t=first;t<end;t++) {
        float v=x[t*p.xStep+i];
        #pragma unroll
        for (uint lag=0;lag<4;lag++) {
            if (p.position+t<lag) continue;
            float value=lag<=t ? x[(t-lag)*p.xStep+i] : ring[(p.position+t-lag)%3*p.width+i];
            float k=p.stride ? taps[lag*p.width+i]+dynamic[t*p.wStep+(i/p.stride)*4+lag] : taps[i*4+3-lag];
            v+=value*k;
        }
        out[t*p.outStep+i]=v*(p.stride ? 1.f/3.f : 0.4472135954999579f);
    }
    if (!blockIdx.y) {
        for (uint t=p.batch-3;t<p.batch;t++)
            ring[(p.position+t)%3*p.width+i]=x[t*p.xStep+i];
    }
}

// The relative projection has 16 channels. For the nearest 1024
// positions, read it with adjacent lanes addressing adjacent lags.
__global__ void wm_ink_softmax(float *scores,const float *x,const float *sink,const float *rel,wm_params p) {
    __shared__ float peaks[8],sums[8];
    uint h=blockIdx.x,t=blockIdx.y;
    p.position+=t;
    uint n=wm_visible(p);
    scores+=t*p.outStep+h*n;
    x+=t*p.xStep+h*16;
    float extra=sink[t*p.yStep+h];
    float peak=extra;
    for (uint i=threadIdx.x;i<n;i+=256) {
        uint lag=n-1-i;
        float bias=0;
        if (lag<p.stride) {
            #pragma unroll
            for (int j=0;j<16;j++) bias+=x[j]*rel[j*p.stride+lag];
        }
        float v=scores[i]+bias;
        scores[i]=v;
        peak=fmaxf(peak,v);
    }
    peak=wm_ink_reduce<true>(peak,peaks);
    float total=0;
    for (uint i=threadIdx.x;i<n;i+=256) {
        float v=expf(scores[i]-peak);
        scores[i]=v;
        total+=v;
    }
    total=wm_ink_reduce(total,sums)+expf(extra-peak);
    for (uint i=threadIdx.x;i<n;i+=256) scores[i]/=total;
}

// Decode a dense BF16 row. Adjacent lanes load adjacent four-channel
// segments. Verification reuses each segment across the candidate block,
// with the same accumulation order as a single target token.
template<int Rows>
__global__ void wm_ink_mv(float *out,const float *x,const uint *w,wm_params p) {
    uint row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    if (row>=p.groups) return;
    float sum[Rows]={};
    const uint2 *weights=reinterpret_cast<const uint2 *>(w)+row*(p.width/4);
    #pragma unroll 2
    for (uint j=lane;j<p.width/4;j+=32) {
        uint2 v=weights[j];
        float a=wm_float(v.x<<16),b=wm_float(v.x&0xffff0000);
        float c=wm_float(v.y<<16),d=wm_float(v.y&0xffff0000);
        #pragma unroll
        for (int t=0;t<Rows;t++) {
            if (Rows!=1 && t>=p.batch) break;
            float4 q=reinterpret_cast<const float4 *>(x+(p.first+t)*p.xStep)[j];
            sum[t]+=q.x*a;
            sum[t]+=q.y*b;
            sum[t]+=q.z*c;
            sum[t]+=q.w*d;
        }
    }
    #pragma unroll
    for (int t=0;t<Rows;t++) {
        if (Rows!=1 && t>=p.batch) break;
        uint pos=p.first+t;
        float v=wm_sum(sum[t]);
        if (!lane) out[pos*p.outStep+wm_slot(p.position+pos,p)*p.stride+row]=v;
    }
}

static void wm_ink_run_mv(cudaStream_t stream,const wm_op &op,wm_params p) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x;
    const uint *w=(const uint *)op.weight;
    const dim3 threads(32,4);
    uint blocks=(p.groups+3)/4;
    if (p.batch==1)
        wm_ink_mv<1><<<blocks,threads,0,stream>>>(out,x,w,p);
    else if (p.batch==2)
        wm_ink_mv<2><<<blocks,threads,0,stream>>>(out,x,w,p);
    else if (p.batch<=4)
        wm_ink_mv<4><<<blocks,threads,0,stream>>>(out,x,w,p);
    else
        wm_ink_mv<8><<<blocks,threads,0,stream>>>(out,x,w,p);
}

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
__global__ void wm_ink_direct(float *out,const float *x,const float *routes,const uint *w,wm_params p) {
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
static void wm_ink_project(cudaStream_t stream,const wm_op &op,wm_params p) {
    dim3 grid((p.groups+3)/4,p.batch),block(32,4);
    auto out=(float *)op.out;
    auto x=(const float *)op.x, routes=(const float *)op.y;
    auto w=(const uint *)op.weight;
    if (op.kind==Q_EXPERT_IN)
        wm_ink_direct<NV,true><<<grid,block,0,stream>>>(out,x,routes,w,p);
    else
        wm_ink_direct<NV,false><<<grid,block,0,stream>>>(out,x,routes,w,p);
}
#endif

// DSpark predicts each token from the previous ID. Factor the Markov
// output W(x_i + H z_i + b) into W x_i + (W H) z_i + W b. W is shared
// with the target, so all masked rows can read it together. Only the
// rank-256 correction has to run after each preceding prediction.
static inline bool wm_ds_can_fold(const wm_op *ops) {
    const wm_op &h=ops[0], &add=ops[1], &v=ops[2];
    return h.params.iteration && h.params.width==256 && h.params.format==1 && h.groups==2304 &&
        add.kind==DS_ADD && add.params.width==h.groups && add.out==h.out &&
        v.kind==PROJECT && v.x==h.out && v.params.width==h.groups && v.params.format==1 &&
        v.params.elements%h.groups==0 && v.params.elements/h.groups%64==0 &&
        v.groups<=v.params.elements/h.groups;
}

__global__ void wm_ds_transpose(float *out,const uint *w,const float *bias) {
    uint col=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    out[r*2304+col]=r==256 ? bias[col] : wm_read(w,col*256+r,1,2304*256);
}

__global__ void wm_ds_correct(float *out,const float *base,const float *folded,const float *x,uint pitch,uint vocab) {
    uint row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=vocab) return;
    float v=folded[256*pitch+row];
    #pragma unroll 8
    for (uint i=0;i<256;i++) v+=folded[i*pitch+row]*x[i];
    out[row]=base[row]+v;
}
