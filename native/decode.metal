// Compute four rows per SIMD group. Rows can be consecutive (dense),
// a pair of gate/up projections, or the four streams of a mixer.
// For a group with scale s and bias b the dot is s*dot(q,x)+b*sum(x).
// Divide x by the nibble place values once and use masked nibbles directly.
template<uint Tokens>
inline void wm_affine_tile(device const uint *w, device const float *x,
                           uint4 rows, constant wm_params &p, uint lane,
                           thread float4 (&sums)[Tokens]) {
    const float4 shift=float4(1.0f,1.0f/16,1.0f/256,1.0f/4096);
    const uint4 masks=uint4(15,240,3840,61440);
    uint4 start=rows*(p.width/8);
    for (uint i=lane;i<p.width/8;i+=32) {
        float4 a[Tokens], b[Tokens];
        float total[Tokens];
        #pragma unroll
        for (uint t=0;t<Tokens;t++) {
            device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.xStep);
            a[t]=v[2*i];
            b[t]=v[2*i+1];
            total[t]=dot(a[t]+b[t],float4(1.0f));
            a[t]*=shift;
            b[t]*=shift;
        }
        #pragma unroll
        for (uint j=0;j<4;j++) {
            uint index=start[j]+i;
            uint word=w[index];
            wm_affine params=wm_affine4(w,index,p);
            float4 lo=float4(uint4(word)&masks), hi=float4(uint4(word>>16)&masks);
            #pragma unroll
            for (uint t=0;t<Tokens;t++) {
                float q=dot(a[t],lo)+dot(b[t],hi);
                sums[t][j]+=q*params.scale+total[t]*params.bias;
            }
        }
    }
}

inline float4 wm_affine_rows(device const uint *w, device const float *x,
                             uint4 rows, constant wm_params &p, uint lane) {
    float4 sums[1]={};
    wm_affine_tile<1>(w,x,rows,p,lane,sums);
    return sums[0];
}

inline float4 wm_sum4(float4 values) {
    return float4(simd_sum(values.x),simd_sum(values.y),simd_sum(values.z),simd_sum(values.w));
}

// One NVFP4 scale covers two consecutive words. Reuse the same input
// vector across four output rows and apply the tensor scale once.
inline float4 wm_nv_rows(device const uint *w, device const float *x,
                         uint first, constant wm_params &p, uint lane) {
    device const float4 *v=reinterpret_cast<device const float4 *>(x);
    device const uchar *scales=reinterpret_cast<device const uchar *>(w+p.elements/8);
    float4 sums=0.0f;
    for (uint i=lane;i<p.width/16;i+=32) {
        float4 a=v[4*i], b=v[4*i+1], c=v[4*i+2], d=v[4*i+3];
        #pragma unroll
        for (uint j=0;j<4;j++) {
            uint idx=(first+j)*(p.width/16)+i;
            uint2 word=reinterpret_cast<device const uint2 *>(w)[idx];
            float lo=dot(a,wm_e2m1x4(word.x,1.0f))+dot(b,wm_e2m1x4(word.x>>16,1.0f));
            float hi=dot(c,wm_e2m1x4(word.y,1.0f))+dot(d,wm_e2m1x4(word.y>>16,1.0f));
            sums[j]+=wm_e4m3(scales[idx])*(lo+hi);
        }
    }
    return wm_sum4(sums)*wm_float(w[p.elements/8+p.elements/64]);
}

kernel void wm_project4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=p.first+group.y, r=group.x*4;
    float4 y=p.format==WM_NVFP4 ? wm_nv_rows(w,x+t*p.xStep,r,p,lane)
                                : wm_sum4(wm_affine_rows(w,x+t*p.xStep,r+uint4(0,1,2,3),p,lane));
    if (!lane) {
        uint dst=t*p.outStep+wm_slot(p.position+t,p)*p.stride+r;
        *reinterpret_cast<device float4 *>(out+dst)=y;
    }
}

// Reuse each packed weight across the anchor and all proposed tokens.
template<uint Tokens>
inline void wm_project_block(device float *out, device const float *x, device const uint *w,
                             constant wm_params &p, uint group, uint lane) {
    uint row=4*group;
    float4 sums[Tokens]={};
    wm_affine_tile<Tokens>(w,x+p.first*p.xStep,row+uint4(0,1,2,3),p,lane,sums);
    #pragma unroll
    for (uint i=0;i<Tokens;i++) {
        float4 y=wm_sum4(sums[i]);
        if (!lane) {
            uint t=p.first+i;
            uint dst=t*p.outStep+wm_slot(p.position+t,p)*p.stride+row;
            *reinterpret_cast<device float4 *>(out+dst)=y;
        }
    }
}

#define WM_PROJECT_BLOCK(n) \
kernel void wm_project_block##n( \
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const uint *w [[buffer(3)]], constant wm_params &p [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
    wm_project_block<n>(out,x,w,p,group,lane); \
}
WM_PROJECT_BLOCK(2)
WM_PROJECT_BLOCK(3)
WM_PROJECT_BLOCK(4)
#undef WM_PROJECT_BLOCK

kernel void wm_expert_in4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *chosen [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, r=group.x*2;
    uint expert=uint(chosen[t*p.yStep+2*(r/p.stride)]);
    uint base=2*expert*p.stride+r%p.stride;
    uint4 rows=base+uint4(0,1,p.stride,p.stride+1);
    float4 gu=wm_sum4(wm_affine_rows(w,x+t*p.xStep,rows,p,lane));
    if (!lane) {
        out[t*p.outStep+r]=wm_expert_gate(gu.x,p)*gu.z;
        out[t*p.outStep+r+1]=wm_expert_gate(gu.y,p)*gu.w;
    }
}

// Four low-rank projections feed one stream mix. The normalized residual
// is read directly instead of materializing all four gate vectors.
kernel void wm_project_mix4(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *norm [[buffer(2)]], device const uint *w [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=p.first+group.y, r=group.x, h=p.groups/4;
    uint4 rows=r+h*uint4(0,1,2,3);
    float4 g=wm_sum4(wm_affine_rows(w,x+t*p.xStep,rows,p,lane));
    if (!lane) {
        float value=0;
        for (uint i=0;i<4;i++) value+=norm[t*4*h+rows[i]]*wm_sigmoid(g[i]);
        out[t*h+r]=value*0.25f;
    }
}

// A prompt SIMD group shares the query, key and gates across two
// state columns. Keep one column per group for short decode batches.
template<uint Columns>
inline void wm_delta_columns(device float *out, device const float *x, device const float *decay,
                             device const float *beta, constant wm_params &p, uint row, uint lane) {
    uint h=row/128, q=(h/p.headsPerKV)*32+lane;
    device float4 *state=reinterpret_cast<device float4 *>(out+p.state)+row*32+lane;
    float4 v[Columns];
    for (uint i=0;i<Columns;i++) v[i]=p.position==0 ? float4(0) : state[i*32];
    for (uint t=0;t<p.batch;t++) {
        device const float *input=x+t*p.xStep;
        device const float4 *in4=reinterpret_cast<device const float4 *>(input);
        float4 key=in4[p.stride/4+q], query=in4[q];
        float a=decay[t*p.yStep+h], b=wm_sigmoid(beta[t*p.wStep+h]);
        for (uint i=0;i<Columns;i++) {
            v[i]*=a;
            float delta=(input[2*p.stride+row+i]-simd_sum(dot(v[i],key)))*b;
            v[i]+=key*delta;
            if (p.undo && t+1<p.batch) state[i*32+(t+1)*p.undo/4]=v[i];
            float value=simd_sum(dot(v[i],query));
            if (!lane) out[t*p.outStep+row+i]=value*rsqrt(128.0f);
        }
    }
    for (uint i=0;i<Columns;i++) state[i*32]=v[i];
}

kernel void wm_delta128(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_delta_columns<1>(out,x,decay,beta,p,row,lane);
}

kernel void wm_delta_pair(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint pair [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_delta_columns<2>(out,x,decay,beta,p,pair*2,lane);
}

// Mistral has 64 output columns per head and three updates per token.
// Two adjacent columns can reuse all three keys, gates and the query.
kernel void wm_m_gdp_pair(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *decay [[buffer(2)]], device const float *beta [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint pair [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    wm_scan128<3,2>(out,x,decay,beta,p,pair/32,2*(pair%32),2*p.groups,lane);
}

// Each SIMD group streams one contiguous 128-element window of V. All
// lanes share the same attention probability and write distinct channels.
kernel void wm_mix_values(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+t+1;
    uint count=p.window ? min(end,p.window) : end;
    uint channel=group.x*128+4*lane, h=channel/p.width;
    uint kv=(h/p.headsPerKV)*p.width+channel%p.width;
    device const float4 *v=reinterpret_cast<device const float4 *>(values+kv);
    device const float *a=probs+t*p.xStep+h*count;
    float4 result=0.0f;
    for (uint i=0;i<count;i++) {
        uint offset=wm_slot(end-count+i,p)*p.stride;
        if (!p.kvBits) result+=a[i]*v[offset/4];
        else {
            float4 unpacked;
            for(uint j=0;j<4;j++) unpacked[j]=wm_kv(values,offset+kv+j,p.kvBits);
            result+=a[i]*unpacked;
        }
    }
    *reinterpret_cast<device float4 *>(out+t*p.outStep+channel)=result;
}

// Stage each row cooperatively, keeping the original 32 partial sums and
// reduction order. The scale follows the row in threadgroup memory.
template<uint Width>
inline float wm_row_scale(threadgroup float *v,ushort tid,float eps) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        float ss=0;
        #pragma unroll 16
        for (uint j=tid;j<Width;j+=32) ss+=v[j]*v[j];
        float scale=1.0f/sqrt(wm_sum(ss)/float(Width)+eps);
        if (!tid) v[Width]=scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v[Width];
}

template<uint Width>
inline void wm_parallel_rms(device float *out,device const float *x,device const float *gain,constant wm_params &p,
                            uint2 group,ushort tid,threadgroup float *v) {
    uint offset=group.x*Width;
    uint t=p.first+group.y;
    x+=t*p.xStep+offset;out+=t*p.outStep+offset;
    #pragma unroll
    for (uint i=tid;i<Width;i+=512) v[i]=x[i];
    float inv=wm_row_scale<Width>(v,tid,p.eps);
    #pragma unroll
    for (uint i=tid;i<Width;i+=512)
        out[i]=v[i]*inv*(p.headsPerKV==1 ? 1.0f : p.headsPerKV==2 ? gain[t*p.yStep+offset+i] : 1.0f+gain[t*p.yStep+offset+i]);
}

// Stage the updated stream once for the residual and its normalization.
kernel void wm_inject_rms(
    device float *residual [[buffer(0)]],device const float *x [[buffer(1)]],
    device const float *gates [[buffer(2)]],device const float *gain [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],device float *out [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[2049];
    uint t=group.y, offset=group.x*2048, base=t*p.outStep+offset;
    float gate=2.0f*wm_sigmoid(gates[t*p.yStep+group.x]/4.0f);
    #pragma unroll
    for (uint i=tid;i<2048;i+=512)
        v[i]=residual[base+i]=residual[base+i]+gate*x[t*p.xStep+i];
    float inv=wm_row_scale<2048>(v,tid,p.eps);
    #pragma unroll
    for (uint i=tid;i<2048;i+=512) out[base+i]=v[i]*inv*(1.0f+gain[offset+i]);
}

kernel void wm_rms_wide(
    device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *gain [[buffer(2)]], constant wm_params &p [[buffer(4)]],
    threadgroup float *values [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    if (p.width==6656) wm_parallel_rms<6656>(out,x,gain,p,group,tid,values);
    else if (p.width==3072) wm_parallel_rms<3072>(out,x,gain,p,group,tid,values);
    else wm_parallel_rms<2048>(out,x,gain,p,group,tid,values);
}

#if defined(WM_EXPERIMENTS)
// Four residual streams, two SIMD groups per stream. The old gates must
// all be read before the next block's four gates replace them.
kernel void wm_residual_norm(
    device float4 *residual [[buffer(0)]], device const float4 *block [[buffer(1)]],
    device float *gates [[buffer(2)]], device const float4 *gain [[buffer(3)]],
    constant wm_params &p [[buffer(4)]], device float4 *normed [[buffer(6)]],
    device const uint2 *inject [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float squares[8];
    threadgroup float4 partial[8];
    uint stream=sg/2, width=p.width/4;
    uint base=token*p.width+stream*width;
    float g=2.0f*wm_sigmoid(gates[4*token+stream]*0.25f);
    float4 values[8];
    float ss=0.0f;
    for (uint j=0;j<8;j++) {
        uint col=(tid%64)+64*j;
        if (col>=width) break;
        float4 v=residual[base+col]+g*block[token*width+col];
        residual[base+col]=v;
        values[j]=v;
        ss+=dot(v,v);
    }
    ss=simd_sum(ss);
    if (!lane) squares[sg]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float scale=rsqrt((squares[2*stream]+squares[2*stream+1])/float(p.width)+p.eps);
    float4 products=0.0f;
    for (uint j=0;j<8;j++) {
        uint col=(tid%64)+64*j;
        if (col>=width) break;
        uint offset=stream*width+col;
        float4 u=values[j]*scale*(1.0f+gain[offset]);
        normed[base+col]=u;
        for (uint r=0;r<4;r++) products[r]+=dot(u,wm_bfloat4(inject[r*p.width+offset]));
    }
    products=wm_sum4(products);
    if (!lane) partial[sg]=products;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<4) {
        float gate=0.0f;
        for (uint i=0;i<8;i++) gate+=partial[i][tid];
        gates[4*token+tid]=gate;
    }
}

// Split the long BF16 control projections across four SIMD groups per
// row. The final reduction is local to the threadgroup.
kernel void wm_wide_bf16(
    device float *out [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device const uint2 *w [[buffer(3)]], constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float parts[4];
    uint t=p.first+group.y, width=p.width/4;
    float4 sum=0.0f;
    for (uint i=tid;i<width;i+=128)
        sum+=x[t*(p.xStep/4)+i]*wm_bfloat4(w[group.x*width+i]);
    float v=simd_sum(dot(sum,float4(1.0f)));
    if (!lane) parts[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) out[t*p.outStep+group.x]=parts[0]+parts[1]+parts[2]+parts[3];
}
#endif

// Rotate at the logical token position but store in a distinct physical
// row for every node. Softmax sees only the prefix and that node's path.
kernel void wm_tree_rope(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                         device const float *gain [[buffer(2)]], constant wm_params &args [[buffer(4)]],
                         constant wm_tree &tree [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_threadgroup]]) {
    wm_params p=args;
    uint t=group.y;
    p.position+=t;
    wm_rope_at(out+t*p.outStep,x+t*p.xStep,gain,p,group.x,lane,p.origin+tree.depth[t]);
}

kernel void wm_tree_softmax(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                            constant wm_params &args [[buffer(4)]], constant wm_tree &tree [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    wm_params p=args;
    uint t=group.y;
    p.position+=tree.depth[t];
    wm_softmax_body(out+t*p.outStep,x+t*p.xStep,nullptr,nullptr,p,group.x,lane);
}

// Packed KV normally uses wm_mix. Preserve its 32-lane reduction while
// mapping logical positions to the rows of the selected ancestors.
kernel void wm_tree_packed_mix(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                              device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                              constant wm_tree &tree [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+tree.depth[t]+1, count=p.window ? min(end,p.window) : end;
    uint h=group.x/128, channel=(h/16)*128+group.x%128;
    scores+=t*p.xStep+h*count;
    float sum=0;
    for (uint k=lane;k<count;k+=32) {
        uint pos=end-count+k;
        if (pos>=p.origin) pos=p.origin+tree.path[t][pos-p.origin];
        sum+=scores[k]*wm_kv(values,wm_slot(pos,p)*p.stride+channel,p.kvBits);
    }
    sum=simd_sum(sum);
    if (!lane) out[t*p.outStep+group.x]=sum;
}

// Muse shares one key between 16 heads. Keep eight queries in registers
// across eight keys, with the same FP32 reduction order as wm_score.
kernel void wm_muse_scores(device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
                           device const float *keys [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                           constant wm_tree &tree [[buffer(8)]],
                           uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+(tree.count ? tree.depth[t] : t)+1, count=p.window ? min(end,p.window) : end;
    uint tiles=(count+7)/8, h=(group.x/tiles)*8, k0=(group.x%tiles)*8;
    if (h>=p.groups) return;
    q+=t*p.xStep+h*128;
    float query[8][4];
    for (uint j=0;j<8;j++) for (uint i=0;i<4;i++) query[j][i]=q[j*128+lane+i*32];
    for (uint k=k0;k<min(k0+8,count);k++) {
        uint pos=end-count+k;
        if (tree.count && pos>=p.origin) pos=p.origin+tree.path[t][pos-p.origin];
        uint base=wm_slot(pos,p)*p.stride+(h/16)*128;
        float acc[8]={};
        for (uint i=0;i<4;i++) {
            float key=wm_kv(keys,base+lane+32*i,p.kvBits);
            for (uint j=0;j<8;j++) acc[j]+=query[j][i]*key;
        }
        for (uint j=0;j<8;j++) {
            float v=simd_sum(acc[j]);
            if (!lane) out[t*p.outStep+(h+j)*count+k]=v/sqrt(128.f);
        }
    }
}

// Split the value channels as well as the heads to occupy more SIMD
// groups at decode time. Each lane accumulates in token order.
kernel void wm_muse_values(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                           device const float *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                           constant wm_tree &tree [[buffer(8)]],
                           uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+(tree.count ? tree.depth[t] : t)+1, count=p.window ? min(end,p.window) : end;
    uint h=(group.x/2)*2, channel=(group.x%2)*64+2*lane;
    uint kv=(h/16)*128+channel;
    scores+=t*p.xStep+h*count;
    float2 a=0, b=0;
    uint slot=wm_slot(end-count,p);
    uint shared=tree.count ? count-min(count,uint(tree.depth[t])+1) : count;
    #pragma unroll 4
    for (uint k=0;k<shared;k++) {
        float2 v=*reinterpret_cast<device const float2 *>(values+slot*p.stride+kv);
        a+=scores[k]*v;
        b+=scores[count+k]*v;
        if (++slot==p.slots) slot=0;
    }
    for (uint k=shared;k<count;k++) {
        uint pos=p.origin+tree.path[t][end-count+k-p.origin];
        float2 v=*reinterpret_cast<device const float2 *>(values+wm_slot(pos,p)*p.stride+kv);
        a+=scores[k]*v;
        b+=scores[count+k]*v;
    }
    out+=t*p.outStep+h*128+channel;
    *reinterpret_cast<device float2 *>(out)=a;
    *reinterpret_cast<device float2 *>(out+128)=b;
}

// A single KV vector feeds eight query heads. Mistral gathers individual
// positions for two such groups per KV head, Qwen consumes four-token
// blocks or dense rows. Preserve the original per-lane reduction order.
template<bool Individual>
inline void wm_gqa_scores(device float *out, device const float *q, device const float *keys,
        device const float *list, constant wm_params &p, uint2 group, ushort lane) {
    uint t=group.y, end=p.position+t+1;
    bool compact=!Individual && p.indexed==WM_COMPACT_BLOCKS;
    uint count=Individual ? min(end,p.window) : (compact ? WM_QWEN_BUDGET+end%4 : end);
    uint h=8*(group.x/count), k=group.x%count;
    if (h>=p.groups) return;
    uint key=k;
    if (Individual) {
        if (end>count) key=uint(list[t*p.wStep+k]);
    } else if (compact) {
        key=uint(list[t*p.wStep+k/4])+k%4;
    } else if (p.indexed==WM_BLOCK_MASK && !list[t*p.wStep+k/4]) {
        if (!lane) for (uint j=0;j<8;j++) out[t*p.outStep+(h+j)*count+k]=-3.4028234e38f;
        return;
    }
    q+=t*p.xStep+h*256;
    uint offset=key*p.stride+(h/(Individual ? 16 : 8))*256;
    float scores[8]={};
    for (uint i=lane;i<256;i+=32) {
        float v=wm_kv(keys,offset+i,p.kvBits);
        #pragma unroll
        for (uint j=0;j<8;j++) scores[j]+=q[j*256+i]*v;
    }
    for (uint j=0;j<8;j++) {
        float v=simd_sum(scores[j]);
        if (!lane) out[t*p.outStep+(h+j)*count+k]=v*(1.f/16);
    }
}

template<bool Individual>
inline void wm_gqa_values(device float *out,device const float *prob,device const float *values,
        device const float *list,constant wm_params &p,uint2 group,ushort lane) {
    uint t=group.y, end=p.position+t+1;
    bool compact=!Individual && p.indexed==WM_COMPACT_BLOCKS;
    uint count=Individual ? min(end,p.window) : (compact ? WM_QWEN_BUDGET+end%4 : end);
    uint h=8*(group.x/64), ch=group.x%64;
    prob+=t*p.xStep+h*count;
    uint offset=(h/(Individual ? 16 : 8))*p.width+4*ch;
    float4 acc[8]={};
    for (uint i=lane;i<(Individual ? count : end);i+=32) {
        uint k=i, pos=i;
        if (Individual) {
            if (end>count) pos=uint(list[t*p.wStep+i]);
        } else if (compact) {
            uint entry=as_type<uint>(list[t*p.wStep+i/4]);
            if (!entry) break;
            k=((entry&WM_RANK_MASK)-1)*4+i%4;
            if (k>=count) break;
            pos=(entry>>WM_RANK_BITS)*32+lane;
        }
        float4 v=wm_kv_vector(values,pos*p.stride+offset,p.kvBits);
        #pragma unroll
        for(uint j=0;j<8;j++) acc[j]+=prob[j*count+k]*v;
    }
    for (uint j=0;j<8;j++) {
        float4 sum=simd_sum(acc[j]);
        if (!lane) *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*256+ch*4)=sum;
    }
}

#define WM_GQA(name, body, individual) \
kernel void name(device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
        device const float *y [[buffer(2)]], device const float *list [[buffer(3)]], \
        constant wm_params &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_threadgroup]]) { \
    body<individual>(out,x,y,list,p,group,lane); \
}
WM_GQA(wm_score_gqa, wm_gqa_scores, false)
WM_GQA(wm_decode_gqa, wm_gqa_values, false)
WM_GQA(wm_m_scores, wm_gqa_scores, true)
WM_GQA(wm_m_values, wm_gqa_values, true)
#undef WM_GQA
