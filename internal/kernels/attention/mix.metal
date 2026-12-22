// Qwen's compact list is chronological. Load each vector once for all
// eight heads, leaving the unfinished block out of the full-block loop.
template<uint Bits>
inline void wm_mix_selected(device float *out, device const float *probs, device const float *values,
                            device const float *list, constant wm_params &p, uint2 group, ushort lane) {
    // Round the dequantized vector before the fused probability update.
    // Folding the scale into the probability changes the FP32 result.
    #pragma clang fp contract(off) reassociate(off)
    uint t=group.y, count=WM_QWEN_BUDGET+(p.position+t+1)%4;
    uint h=(group.x/2)*8, channel=(group.x%2)*128+4*lane;
    uint kv=(h/8)*256+channel;
    probs+=t*p.xStep+h*count;
    list+=t*p.wStep;
    float4 result[8]={};
    for (uint base=0;base<WM_QWEN_BUDGET;base+=4) {
        uint key=uint(list[base/4]);
        #pragma unroll
        for (uint i=0;i<4;i++) {
            float4 v=wm_kv_vector(values,(key+i)*p.stride+kv,Bits);
            #pragma unroll
            for (uint j=0;j<8;j++) result[j]=fma(probs[j*count+base+i],v,result[j]);
        }
    }
    for (uint i=WM_QWEN_BUDGET;i<count;i++) {
        uint key=uint(list[WM_QWEN_BUDGET/4])+i%4;
        float4 v=wm_kv_vector(values,key*p.stride+kv,Bits);
        for (uint j=0;j<8;j++) result[j]=fma(probs[j*count+i],v,result[j]);
    }
    for (uint j=0;j<8;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*256+channel)=result[j];
}

kernel void wm_attention_mix_blocks(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], device const float *list [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (p.kvBits==8) wm_mix_selected<8>(out,probs,values,list,p,group,lane);
    else if (p.kvBits==4) wm_mix_selected<4>(out,probs,values,list,p,group,lane);
    else wm_mix_selected<0>(out,probs,values,list,p,group,lane);
}

// Reuse each value vector across four query heads sharing the same KV
// head. All four accumulators still visit the keys in chronological order.
kernel void wm_attention_mix_gqa(
    device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
    device const float *values [[buffer(2)]], device const float *mask [[buffer(3)]],
    constant wm_params &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+(p.bidirectional ? p.batch : t+1);
    uint count=p.window ? min(end,p.window) : end;
    uint h=4*(group.x*128/p.width), channel=group.x*128%p.width+4*lane;
    uint kv=h/p.headsPerKV*p.width+channel;
    device const float *a=probs+t*p.xStep+h*count;
    float4 result[4]={};
    if (p.kvBits) {
        // Match the packed wm_attention_mix_values arithmetic on Apple silicon. The
        // compiler scales the first three channels before multiplying by
        // probability and folds the last scale into the probability.
        // A rounding change here can alter later MoE routing decisions.
        #pragma clang fp contract(off) reassociate(off)
        for (uint i=0;i<count;i++) {
            if (p.indexed && !mask[t*p.wStep+i/4]) continue;
            float scale;
            float4 codes=wm_kv_codes(values,i*p.stride+kv,p.kvBits,scale);
            float3 scaled=codes.xyz*scale;
            for (uint j=0;j<4;j++) {
                float prob=a[j*count+i];
                result[j].xyz+=prob*scaled;
                result[j].w+=(prob*scale)*codes.w;
            }
        }
    } else if (p.indexed) {
        // All query heads share one four-key selection mask. A skipped
        // group has exactly zero probability after softmax.
        for (uint base=0;base<count;base+=4) {
            if (!mask[t*p.wStep+base/4]) continue;
            #pragma unroll
            for (uint i=0;i<4;i++) {
                if (base+i>=count) break;
                float4 v=wm_kv_vector(values,(base+i)*p.stride+kv,p.kvBits);
                for (uint j=0;j<4;j++) result[j]+=a[j*count+base+i]*v;
            }
        }
    } else {
        uint slot=wm_slot(end-count,p);
        for (uint i=0;i<count;i++) {
            float4 v=wm_kv_vector(values,slot*p.stride+kv,p.kvBits);
            for (uint j=0;j<4;j++) result[j]+=a[j*count+i]*v;
            if (++slot==p.slots) slot=0;
        }
    }
    for (uint j=0;j<4;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*p.width+channel)=result[j];
}

// A half SIMD group consumes 64 channels for four query heads. Both
// halves share value rows, and adjacent groups cover the other channels.
kernel void wm_attention_mix_muse_prompt(device float *out [[buffer(0)]], device const float *probs [[buffer(1)]],
                               device const float4 *values [[buffer(2)]], constant wm_params &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=group.y, end=p.position+t+1;
    uint count=p.window ? min(end,p.window) : end;
    uint h=(group.x/2)*8+(lane/16)*4, channel=(group.x%2)*16+lane%16;
    uint kv=h/16*32+channel;
    device const float *a=probs+t*p.xStep+h*count;
    float4 result[4]={};
    uint slot=wm_slot(end-count,p);
    #pragma unroll 4
    for (uint i=0;i<count;i++) {
        float4 v=values[slot*(p.stride/4)+kv];
        for (uint j=0;j<4;j++) result[j]+=a[j*count+i]*v;
        if (++slot==p.slots) slot=0;
    }
    for (uint j=0;j<4;j++)
        *reinterpret_cast<device float4 *>(out+t*p.outStep+(h+j)*128+channel*4)=result[j];
}
