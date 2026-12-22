// Muse prefill uses 128 channels per head and 16 queries per KV head.
// Each warp reads 8 consecutive key positions from one 16-channel strip.
// For full attention, transpose complete value tiles once during packing.
// A sliding window can start on any key, so transpose it inside the warp.
template<bool Transpose>
__global__ void wm_attention_muse_flash_pack(uint2 *dst,const float *keys,const float *values,wm_params p,uint first,uint count) {
    uint d=threadIdx.x%4,g=threadIdx.x/4,j=threadIdx.y;
    uint k=blockIdx.x*8+g,h=blockIdx.y;
    if (k>=count) return;
    uint offset=wm_slot(first+k,p)*p.stride+h*128+j*16;
    dst+=(h*count*16+j*count+k)*4+d;
    dst[0]=wm_half_quad(keys+offset+4*d);
    values+=offset+2*d;
    uint a=wm_half_pair(values[0],values[1]), b=wm_half_pair(values[8],values[9]);
    if (Transpose) {
        a=wm_transpose_half(a);
        b=wm_transpose_half(b);
    }
    dst[count*32]=make_uint2(a,b);
}

// One warp shares a complete key and value tile across the 16 query
// heads of a Muse group. Multiply Q*K^T and then softmax(scores)*V so
// the probabilities are already laid out as the next left operand.
template<bool Transpose>
__global__ void wm_attention_muse_flash(float *out,const float *q,const uint2 *packed,
                               wm_params p,uint first,uint size,uint step) {
    unsigned t=blockIdx.x*blockDim.y+threadIdx.y;
    if (t>=p.batch) return;
    uint lane=threadIdx.x, g=lane/4, l=lane%4;
    uint h=blockIdx.y*16+g;
    q+=t*p.xStep+h*128+4*l;
    packed+=blockIdx.y*size*64+l;
    uint end=p.position+t+1;
    uint count=p.window ? min(end,p.window) : end;
    uint2 query[2][8];
    #pragma unroll
    for (uint j=0;j<8;j++) {
        query[0][j]=wm_half_quad(q+j*16);
        query[1][j]=wm_half_quad(q+8*128+j*16);
    }
    float acc[16][4]={};
    float peak[2]={-3.4028234e38f,-3.4028234e38f}, sum[2][2]={};
    packed+=(end-count-first)*4;
    #pragma unroll 1
    for (uint base=0;base<count;base+=32) {
        uint idx[4];
        #pragma unroll
        for (uint i=0;i<4;i++) {
            // A transposed tile needs all eight lanes, even when the
            // causal mask hides some keys at the end of this row.
            uint k=base+8*i;
            idx[i]=4*(Transpose ? min(k,size-8)+g : min(k+g,count-1));
        }
        float dot[4][4]={};
        #pragma unroll
        for (uint j=0;j<8;j++) {
            #pragma unroll
            for (uint i=0;i<4;i++) {
                wm_half_mma(dot[i],query[0][j],query[1][j],packed[idx[i]+4*j*size]);
            }
        }
        #pragma unroll
        for (uint u=0;u<2;u++) {
            // The two partial sums preserve the original eight-key
            // reduction order when lanes own adjacent keys.
            float m=peak[u];
            #pragma unroll
            for (uint i=0;i<4;i++) {
                #pragma unroll
                for (uint a=0;a<2;a++) {
                    float &s=dot[i][u*2+a];
                    s=base+8*i+l*2+a<count ? s*0.08838834764831845f : -3.4028234e38f;
                    m=fmaxf(m,s);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
            float scale=__expf(peak[u]-m);
            sum[u][0]*=scale; sum[u][1]*=scale;
            peak[u]=m;
            #pragma unroll
            for (uint j=0;j<16;j++) {
                acc[j][u*2]*=scale;
                acc[j][u*2+1]*=scale;
            }
            #pragma unroll
            for (uint i=0;i<4;i++) {
                #pragma unroll
                for (uint a=0;a<2;a++) {
                    float &s=dot[i][u*2+a];
                    s=__expf(s-m);
                    sum[u][a]+=s;
                }
            }
        }
        #pragma unroll
        for (uint i=0;i<2;i++) {
            float *a=dot[i*2], *b=dot[i*2+1];
            uint2 lo=make_uint2(wm_half_pair(a[0],a[1]),wm_half_pair(b[0],b[1]));
            uint2 hi=make_uint2(wm_half_pair(a[2],a[3]),wm_half_pair(b[2],b[3]));
            #pragma unroll
            for (uint j=0;j<8;j++) {
                uint2 u=packed[idx[2*i]+(j+8)*4*size];
                uint2 v=packed[idx[2*i+1]+(j+8)*4*size];
                if (!Transpose) {
                    u=make_uint2(wm_transpose_half(u.x),wm_transpose_half(u.y));
                    v=make_uint2(wm_transpose_half(v.x),wm_transpose_half(v.y));
                }
                wm_half_mma(acc[2*j],lo,hi,make_uint2(u.x,v.x));
                wm_half_mma(acc[2*j+1],lo,hi,make_uint2(u.y,v.y));
            }
        }
    }
    #pragma unroll
    for (uint u=0;u<2;u++) {
        float den=sum[u][0]+sum[u][1];
        den+=__shfl_xor_sync(0xffffffff,den,1);
        den+=__shfl_xor_sync(0xffffffff,den,2);
        float inv=1.0f/den;
        float2 *dest=reinterpret_cast<float2 *>(out+t*step+(h+8*u)*128+2*l);
        #pragma unroll
        for (uint j=0;j<16;j++) dest[j*4]=make_float2(acc[j][u*2]*inv,acc[j][u*2+1]*inv);
    }
}

template<bool Transpose>
static void wm_launch_attention_muse_flash(cudaStream_t stream,float *out,const float *q,
                               const float *k,const float *v,uint2 *packed,
                               wm_params p,uint first,uint count,uint step) {
    uint heads=p.groups/16;
    wm_attention_muse_flash_pack<Transpose><<<dim3((count+7)/8,heads),dim3(32,8),0,stream>>>(
        packed,k,v,p,first,count);
    wm_attention_muse_flash<Transpose><<<dim3((p.batch+3)/4,heads),dim3(32,4),0,stream>>>(
        out,q,packed,p,first,count,step);
}

static void wm_launch_attention_muse_prefill(cudaStream_t stream,float *out,const float *q,
                            const float *k,const float *v,uint2 *packed,
                            wm_params p,uint first,uint count,uint step) {
    if (!p.window && count%8==0)
        wm_launch_attention_muse_flash<true>(stream,out,q,k,v,packed,p,first,count,step);
    else
        wm_launch_attention_muse_flash<false>(stream,out,q,k,v,packed,p,first,count,step);
}
