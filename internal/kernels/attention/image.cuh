// Image encoders attend to every patch of a frame. Split queries, keys and
// values into leading and residual BF16 planes so the tensor cores keep the
// accuracy of the FP32 kernel. Heads are padded to a multiple of 16.

// Store the fragments of each 16x16 key and value tile by lane. Keys index
// the rows of their tile and values the columns, so neither needs a transpose.
template<uint D>
__global__ void wm_attention_image_pack(uint4 *packed,const float *keys,const float *values,wm_params p,uint tiles) {
    uint lane=threadIdx.x, g=lane/4, l=lane%4, j=threadIdx.y;
    uint k=blockIdx.x*16, h=blockIdx.y, c=j*16;
    auto pair=[&](const float *x,uint r0,uint c0,uint r1,uint c1) {
        x+=h*p.width;
        return wm_bf_planes(make_float2(r0<p.state && c0<p.width ? x[r0*p.stride+c0] : 0.0f,
                                        r1<p.state && c1<p.width ? x[r1*p.stride+c1] : 0.0f));
    };
    packed+=((h*tiles+blockIdx.x)*(D/16)+j)*128+lane;
    uint r=k+g, s=c+4*l;
    uint2 a=pair(keys,r,s,r,s+1), b=pair(keys,r+8,s,r+8,s+1);
    uint2 e=pair(keys,r,s+2,r,s+3), f=pair(keys,r+8,s+2,r+8,s+3);
    packed[0]=make_uint4(a.x,b.x,e.x,f.x);
    packed[32]=make_uint4(a.y,b.y,e.y,f.y);
    r=k+2*l; s=c+g;
    a=pair(values,r,s,r+1,s); b=pair(values,r,s+8,r+1,s+8);
    e=pair(values,r+8,s,r+9,s); f=pair(values,r+8,s+8,r+9,s+8);
    packed[64]=make_uint4(a.x,b.x,e.x,f.x);
    packed[96]=make_uint4(a.y,b.y,e.y,f.y);
}

// Skip the product of the two residuals. Each is at most 1/256 of its
// leading plane.
__device__ __forceinline__ void wm_mma_planes(float *v,uint4 hi,uint4 lo,uint4 x) {
    wm_mma_bf(v,hi.x,hi.y,hi.z,hi.w,x.x,x.y);
    wm_mma_bf(v,hi.x,hi.y,hi.z,hi.w,x.z,x.w);
    wm_mma_bf(v,lo.x,lo.y,lo.z,lo.w,x.x,x.y);
}

// One warp computes 16 queries of a head and streams 32 keys at a time.
template<uint D>
__global__ void wm_attention_image(float *out,const float *q,const uint4 *packed,wm_params p,uint tiles) {
    constexpr uint Parts=D/16;
    uint lane=threadIdx.x, g=lane/4, l=lane%4, h=blockIdx.y;
    uint first=(blockIdx.x*blockDim.y+threadIdx.y)*16, pitch=p.slots*p.width;
    if (first>=p.elements) return;
    q+=h*p.width;
    out+=h*p.width;
    packed+=h/p.headsPerKV*tiles*Parts*128+lane;
    uint4 query[2][Parts];
    #pragma unroll
    for (uint u=0;u<2;u++) {
        uint t=first+8*u+g;
        #pragma unroll
        for (uint j=0;j<Parts;j++) {
            float v[4];
            #pragma unroll
            for (uint i=0;i<4;i++) {
                uint c=j*16+4*l+i;
                v[i]=t<p.elements && c<p.width ? q[t*pitch+c] : 0.0f;
            }
            uint2 a=wm_bf_planes(make_float2(v[0],v[1])), b=wm_bf_planes(make_float2(v[2],v[3]));
            query[u][j]=make_uint4(a.x,b.x,a.y,b.y);
        }
    }
    float acc[2][Parts][4]={}, sum[2][2]={}, peak[2][2]={{-3.4028234e38f,-3.4028234e38f},{-3.4028234e38f,-3.4028234e38f}};
    for (uint base=0;base<p.state;base+=32,packed+=2*Parts*128) {
        float dot[2][2][4]={};
        #pragma unroll
        for (uint i=0;i<2;i++) {
            #pragma unroll
            for (uint j=0;j<Parts;j++) {
                const uint4 *tile=packed+(i*Parts+j)*128;
                uint4 hi=tile[0], lo=tile[32];
                wm_mma_planes(dot[0][i],hi,lo,query[0][j]);
                wm_mma_planes(dot[1][i],hi,lo,query[1][j]);
            }
        }
        uint4 prob[2][2];
        #pragma unroll
        for (uint u=0;u<2;u++) {
            // Rescale the running softmax when this tile has a new maximum.
            #pragma unroll
            for (uint c=0;c<2;c++) {
                float top=peak[u][c];
                #pragma unroll
                for (uint i=0;i<4;i++) {
                    float &s=dot[u][i/2][i%2*2+c];
                    s=base+8*i+g<p.state ? s*p.queryScale : -3.4028234e38f;
                    top=fmaxf(top,s);
                }
                #pragma unroll
                for (uint i=4;i<=16;i*=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,i));
                float scale=expf(peak[u][c]-top);
                peak[u][c]=top;
                sum[u][c]*=scale;
                #pragma unroll
                for (uint j=0;j<Parts;j++) {
                    acc[u][j][c]*=scale;
                    acc[u][j][c+2]*=scale;
                }
                #pragma unroll
                for (uint i=0;i<4;i++) {
                    float &s=dot[u][i/2][i%2*2+c];
                    s=expf(s-top);
                    sum[u][c]+=s;
                }
            }
            #pragma unroll
            for (uint i=0;i<2;i++) {
                float *s=dot[u][i];
                uint2 a=wm_bf_planes(make_float2(s[0],s[1])), b=wm_bf_planes(make_float2(s[2],s[3]));
                prob[u][i]=make_uint4(wm_transpose_half(a.x),wm_transpose_half(b.x),
                                      wm_transpose_half(a.y),wm_transpose_half(b.y));
            }
        }
        #pragma unroll
        for (uint i=0;i<2;i++) {
            #pragma unroll
            for (uint j=0;j<Parts;j++) {
                const uint4 *tile=packed+(i*Parts+j)*128;
                uint4 hi=tile[64], lo=tile[96];
                wm_mma_planes(acc[0][j],hi,lo,prob[0][i]);
                wm_mma_planes(acc[1][j],hi,lo,prob[1][i]);
            }
        }
    }
    #pragma unroll
    for (uint u=0;u<2;u++) {
        #pragma unroll
        for (uint c=0;c<2;c++) {
            uint t=first+8*u+2*l+c;
            float total=sum[u][c];
            #pragma unroll
            for (uint i=4;i<=16;i*=2) total+=__shfl_xor_sync(0xffffffff,total,i);
            if (t>=p.elements) continue;
            #pragma unroll
            for (uint j=0;j<Parts;j++) {
                uint d=j*16+g;
                if (d<p.width) out[t*pitch+d]=acc[u][j][c]/total;
                if (d+8<p.width) out[t*pitch+d+8]=acc[u][j][c+2]/total;
            }
        }
    }
}

template<uint D>
static cudaError_t wm_launch_attention_image(Device *d,const wm_op &op,wm_params p) {
    // The stream keeps its workspace, so pack a few heads at a time
    // instead of growing it for the largest images.
    uint tiles=(p.state+31)/32*2, heads=p.slots/p.headsPerKV;
    size_t bytes=size_t(tiles)*(D/16)*128*sizeof(uint4);
    uint pass=std::max(1u,std::min(heads,uint((64u<<20)/bytes)));
    cudaError_t rc=reserve(d,bytes*pass);
    if (rc!=cudaSuccess) return rc;
    auto data=(uint4 *)d->packed;
    for (uint h=0;h<heads;h+=pass) {
        uint n=std::min(pass,heads-h), kv=h*p.width, first=kv*p.headsPerKV;
        wm_attention_image_pack<D><<<dim3(tiles,n),dim3(32,D/16),0,d->stream>>>(
            data,(const float *)op.y+kv,(const float *)op.weight+kv,p,tiles);
        wm_attention_image<D><<<dim3((p.elements+63)/64,n*p.headsPerKV),dim3(32,4),0,d->stream>>>(
            (float *)op.out+first,(const float *)op.x+first,data,p,tiles);
    }
    return cudaGetLastError();
}
