// A block stages 32 queries and 64 keys. Each warp updates two
// adjacent 32-key strips, keeping eight query accumulators for each.
__global__ void wm_attention_score_prefill(float *out,const float *q,const float *keys,
                               const float *mask,wm_params p) {
    __shared__ float data[64][33], query[32][32];
    uint tid=threadIdx.x,lane=tid%32,warp=tid/32;
    uint h=blockIdx.y, t0=blockIdx.z*32;
    uint begin=p.position+t0+1;
    uint k0=blockIdx.x*64+(p.window && begin>p.window ? begin-p.window : 0);
    uint end=p.position+min(t0+32,p.batch);
    if (k0>=end) return;
    uint head=(h/p.headsPerKV)*p.width;
    uint slot=wm_slot(k0,p);
    float scores[8][2]={};
    for (uint d=0;d<p.width;d+=32) {
        #pragma unroll
        for (uint i=0;i<16;i++) {
            uint row=warp+4*i, k=k0+row;
            uint s=slot+row;
            if (p.slots && s>=p.slots) s-=p.slots;
            data[row][lane]=k<end ? wm_kv(keys,s*p.stride+head+d+lane,p.kvBits) : 0.0f;
            if (i<8) {
                uint t=t0+row;
                query[row][lane]=t<p.batch ? q[t*p.xStep+h*p.width+d+lane] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint j=0;j<32;j++) {
            #pragma unroll
            for (uint u=0;u<8;u++) {
                #pragma unroll
                for (uint v=0;v<2;v++) scores[u][v]+=query[warp+4*u][j]*data[lane+32*v][j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (uint u=0;u<8;u++) {
        uint t=t0+warp+4*u, limit=p.position+t+1;
        uint count=p.window ? min(p.window,limit) : limit;
        uint first=limit-count;
        #pragma unroll
        for (uint v=0;v<2;v++) {
            uint k=k0+lane+32*v;
            if (t<p.batch && k>=first && k<limit) {
                bool skip=p.indexed && mask[t*p.wStep+k/4]==0.0f;
                out[t*p.outStep+h*count+(k-first)]=skip ? -3.4028234e38f : scores[u][v]/sqrtf(float(p.width));
            }
        }
    }
}

// Read adjacent value channels and reuse the vector for eight queries.
// The union of eight consecutive windows spans at most window+7 keys.
__global__ void wm_attention_mix_prefill(float *out,const float *prob,const float *values,wm_params p) {
    uint channel=blockIdx.x*128+threadIdx.x*4;
    uint h=channel/p.width, kv=(h/p.headsPerKV)*p.width+channel%p.width;
    uint t0=blockIdx.y*8;
    uint begin=p.position+t0+1;
    uint first=p.window && begin>p.window ? begin-p.window : 0;
    uint end=p.position+min(t0+8,p.batch);
    uint slot=wm_slot(first,p);
    float4 acc[8]={};
    for (uint i=first;i<end;i++) {
        uint base=slot*p.stride+kv;
        if (++slot==p.slots) slot=0;
        float4 v;
        if (!p.kvBits) v=*reinterpret_cast<const float4 *>(values+base);
        else v=make_float4(wm_kv(values,base,p.kvBits),wm_kv(values,base+1,p.kvBits),
                           wm_kv(values,base+2,p.kvBits),wm_kv(values,base+3,p.kvBits));
        #pragma unroll
        for (uint u=0;u<8;u++) {
            uint t=t0+u, limit=p.position+t+1;
            uint count=p.window ? min(p.window,limit) : limit;
            uint start=limit-count;
            if (t<p.batch && i>=start && i<limit) {
                float a=prob[t*p.xStep+h*count+(i-start)];
                acc[u].x+=a*v.x; acc[u].y+=a*v.y;
                acc[u].z+=a*v.z; acc[u].w+=a*v.w;
            }
        }
    }
    #pragma unroll
    for (uint u=0;u<8;u++) {
        uint t=t0+u;
        if (t<p.batch)
            *reinterpret_cast<float4 *>(out+t*p.outStep+channel)=acc[u];
    }
}
