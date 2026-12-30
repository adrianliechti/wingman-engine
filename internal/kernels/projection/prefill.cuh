// FP32 prompt projection. Stage each [64,32] weight tile once for up to
// 32 tokens. Padding the transposed tiles avoids shared memory bank conflicts.
// No inter-block synchronization, including the partial last token tile.
__global__ void wm_projection_dense_mm(float *out,const float *x,const uint *w,wm_params p) {
    __shared__ float a[32][33], b[32][65];
    const uint tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const uint r0=blockIdx.x*64,t0=blockIdx.y*32;
    float acc[8][2]={};
    for (uint k=0;k<p.width;k+=32) {
        uint t=t0+tid/4, col=(tid%4)*8;
        #pragma unroll
        for (uint j=0;j<8;j++)
            a[col+j][tid/4]=t<p.batch ? x[t*p.xStep+k+col+j] : 0.0f;
        #pragma unroll
        for (uint i=0;i<2;i++) {
            uint r=tid/4+i*32, base=(r0+r)*p.width+k+col;
            if (p.format==1) {
                #pragma unroll
                for (uint j=0;j<4;j++) {
                    uint pair=w[base/2+j];
                    b[col+2*j][r]=wm_float(pair<<16);
                    b[col+2*j+1][r]=wm_float(pair&0xffff0000u);
                }
            } else if (p.format==8 || p.format==0 || p.format==2) {
                #pragma unroll
                for (uint j=0;j<8;j++) b[col+j][r]=wm_read(w,base+j,p.format,p.elements);
            } else {
                uint bits=w[base/8];
                wm_affine scale;
                if (p.format==WM_NVFP4) scale.scale=wm_nv_scale(w,base,p.elements);
                else scale=wm_affine4(w,base/8,p);
                #pragma unroll
                for (uint j=0;j<8;j++)
                    b[col+j][r]=p.format==WM_NVFP4 ? wm_mx(bits>>(4*j),scale.scale) :
                        float((bits>>(4*j))&15u)*scale.scale+scale.bias;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint j=0;j<32;j++) {
            float lo=b[j][lane], hi=b[j][lane+32];
            #pragma unroll
            for (uint u=0;u<8;u++) {
                float v=a[j][warp+4*u];
                acc[u][0]+=v*lo;
                acc[u][1]+=v*hi;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint u=0;u<8;u++) {
        uint t=t0+warp+4*u;
        if (t<p.batch) {
            uint dst=(p.stride ? wm_slot(p.position+t,p)*p.stride : t*p.outStep)+r0+lane;
            out[dst]=acc[u][0];
            out[dst+32]=acc[u][1];
        }
    }
}

// Each warp covers one 256-element group per iteration. Neighboring lanes
// fetch adjacent packed words. Vector loads avoid eight strided passes over x.
// In Muse verification, share a weight word across tokens and each
// pair of input vectors across Rows output channels. Each dot product
// keeps the same lane order and FP32 reduction as single-token decode.
template<int Format, int Tokens, int Rows=1>
__global__ void wm_projection_dense_mv(float *out, const float *x, const uint *w, wm_params p) {
    if (p.stride) wm_decode_params(p);
    const uint row=blockIdx.x*4+threadIdx.y*Rows, first=blockIdx.y*Tokens, l=threadIdx.x;
    float sum[Rows][Tokens]={};
    constexpr int Unroll=Rows>1 ? 1 : 2;
    #pragma unroll Unroll
    for (uint i=l;i<p.width/8;i+=32) {
        float4 lo[Tokens], hi[Tokens];
        float total[Tokens];
        #pragma unroll
        for (int u=0;u<Tokens;u++) {
            uint t=p.first+(first+u<p.batch ? first+u : 0);
            const float4 *v=reinterpret_cast<const float4 *>(x+t*p.xStep);
            float4 a=lo[u]=v[2*i], b=hi[u]=v[2*i+1];
            total[u]=(a.x+b.x)+(a.y+b.y)+(a.z+b.z)+(a.w+b.w);
        }
        #pragma unroll
        for (int r=0;r<Rows;r++) {
            const uint idx=(row+r)*(p.width/8)+i;
            float scale, bias=0, code[8];
            if (Format==WM_NVFP4) {
                uint word=w[idx];
                scale=wm_nv_scale(w,idx*8,p.elements);
                #pragma unroll
                for (int j=0;j<4;j++) {
                    float2 v=wm_mx_pair(word>>(8*j),scale);
                    code[2*j]=v.x;
                    code[2*j+1]=v.y;
                }
            } else if (Format==8) {
                uint2 octets=reinterpret_cast<const uint2 *>(w)[idx];
                uint group=p.elements/4+idx/8;
                scale=wm_float(w[group]);
                bias=wm_float(w[group+p.elements/64]);
                #pragma unroll
                for (int j=0;j<8;j++) code[j]=float(reinterpret_cast<const unsigned char *>(&octets)[j]);
            } else {
                uint word=w[idx];
                if (Format==WM_FRACTIONAL) {
                    uint meta=w[p.elements/8+idx/32];
                    scale=wm_half(meta);
                    bias=wm_half(meta>>16);
                } else {
                    wm_affine group=wm_affine4(w,idx,p);
                    scale=group.scale;
                    bias=group.bias;
                }
                #pragma unroll
                for (int j=0;j<8;j++) code[j]=float((word>>(4*j))&15u);
            }
            #pragma unroll
            for (int u=0;u<Tokens;u++) {
                float4 a=lo[u], b=hi[u];
                if (Format==WM_NVFP4) {
                    sum[r][u]+=a.x*code[0]; sum[r][u]+=a.y*code[1]; sum[r][u]+=a.z*code[2]; sum[r][u]+=a.w*code[3];
                    sum[r][u]+=b.x*code[4]; sum[r][u]+=b.y*code[5]; sum[r][u]+=b.z*code[6]; sum[r][u]+=b.w*code[7];
                } else {
                    float q=a.x*code[0]+a.y*code[1]+a.z*code[2]+a.w*code[3]
                           +b.x*code[4]+b.y*code[5]+b.z*code[6]+b.w*code[7];
                    if (Format==WM_FRACTIONAL) sum[r][u]+=(q+total[u]*bias)*scale;
                    else sum[r][u]+=q*scale+total[u]*bias;
                }
            }
        }
    }
    #pragma unroll
    for (int r=0;r<Rows;r++) {
        #pragma unroll
        for (int u=0;u<Tokens;u++) {
            uint t=p.first+first+u;
            float v=wm_sum(sum[r][u]);
            if (!l && first+u<p.batch) out[t*p.outStep+wm_slot(p.position+t,p)*p.stride+row+r]=v;
        }
    }
}

template<int Format>
static void wm_launch_projection_mv(cudaStream_t stream, const wm_op &op, wm_params p) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x;
    const uint *w=(const uint *)op.weight;
    constexpr bool muse=Format==WM_FRACTIONAL || Format==WM_NVFP4;
    constexpr int rows4=muse ? 2 : 1, rows8=muse ? 4 : 1;
    if (p.batch==1)
        wm_projection_dense_mv<Format,1><<<p.groups/4,dim3(32,4),0,stream>>>(out,x,w,p);
    else if (p.batch==2)
        wm_projection_dense_mv<Format,2><<<p.groups/4,dim3(32,4),0,stream>>>(out,x,w,p);
    else if (p.batch<=4)
        wm_projection_dense_mv<Format,4,rows4><<<p.groups/4,dim3(32,4/rows4),0,stream>>>(out,x,w,p);
    else {
        dim3 blocks(p.groups/4,(p.batch+7)/8);
        wm_projection_dense_mv<Format,8,rows8><<<blocks,dim3(32,4/rows8),0,stream>>>(out,x,w,p);
    }
}

// The Qwen decay, beta and shared-expert gates are too narrow for the
// 64-row tensor tiles. Reuse both sides of the dot product in registers
// without changing the 32 partial sums or their FP32 reduction order.
template<int Rows,int Tokens>
__global__ void wm_projection_bf16_narrow(float *__restrict__ out,const float *__restrict__ x,
                                  const uint *__restrict__ w,wm_params p) {
    uint lane=threadIdx.x, row=blockIdx.x*Rows;
    uint first=(blockIdx.y*blockDim.y+threadIdx.y)*Tokens;
    if (first>=p.batch) return;
    float acc[Rows][Tokens]={};
    w+=row*1024+lane/2;
    #pragma unroll 16
    for (uint k=0;k<2048;k+=32) {
        float a[Tokens];
        #pragma unroll
        for (uint t=0;t<Tokens;t++) a[t]=x[min(first+t,p.batch-1)*p.xStep+k+lane];
        #pragma unroll
        for (uint j=0;j<Rows;j++) {
            uint pair=w[j*1024+k/2];
            float v=wm_float(lane%2 ? pair&0xffff0000u : pair<<16);
            #pragma unroll
            for (uint t=0;t<Tokens;t++) acc[j][t]+=a[t]*v;
        }
    }
    #pragma unroll
    for (uint j=0;j<Rows;j++) {
        #pragma unroll
        for (uint t=0;t<Tokens;t++) {
            float total=wm_sum(acc[j][t]);
            if (!lane && first+t<p.batch) out[(first+t)*p.outStep+row+j]=total;
        }
    }
}

// The Mistral dense stack and output head are BF16. Share each weight
// between verification rows or independent sessions without changing
// the reduction order. The two-row verification tile is always full.
template<uint Tokens>
__global__ void wm_projection_bf16_rows(float *out,const float *x,const uint *w,wm_params p) {
    uint r=blockIdx.x*4+threadIdx.y, l=threadIdx.x;
    w+=r*(p.width/2)+l/2;
    float acc[Tokens]={};
    #pragma unroll 4
    for (uint i=0;i<p.width;i+=32) {
        uint pair=w[i/2];
        float v=wm_float(l%2 ? pair&0xffff0000u : pair<<16);
        #pragma unroll
        for (uint t=0;t<Tokens;t++)
            if (Tokens==2 || t<p.batch) acc[t]+=x[l+i+t*p.xStep]*v;
    }
    #pragma unroll
    for (uint t=0;t<Tokens;t++) {
        if (Tokens==2 || t<p.batch) {
            float sum=wm_sum(acc[t]);
            if (!l) out[t*p.outStep+wm_slot(p.position+t,p)*p.stride+r]=sum;
        }
    }
}

template<int Unroll>
__device__ __forceinline__ float wm_gate_sum(const float *input,const uint *words,uint lane) {
    float acc=0;
    #pragma unroll Unroll
    for (int i=0;i<8192;i+=32) {
        uint pair=words[i/2+lane/2];
        float v=wm_float(lane%2 ? pair&0xffff0000u : pair<<16);
        acc+=input[i+lane]*v;
    }
    return wm_sum(acc);
}

// Four BF16 gate outputs alone cannot fill a device. Cooperatively load
// each row, then leave the accumulation in its original warp order.
__global__ void wm_projection_bf16_gate(float *out,const float *x,const uint *w,wm_params p) {
    __shared__ float input[8192];
    __shared__ uint words[4096];
    uint row=blockIdx.x, token=p.first+blockIdx.y, tid=threadIdx.x;
    x+=token*p.xStep;
    w+=row*4096;
    #pragma unroll
    for (int i=0;i<8192;i+=256)
        input[i+tid]=x[i+tid];
    #pragma unroll
    for (int i=0;i<4096;i+=256)
        words[i+tid]=w[i+tid];
    __syncthreads();
    if (tid>=32) return;
    float acc=wm_gate_sum<16>(input,words,tid);
    if (!tid) out[token*p.outStep+row]=acc;
}
