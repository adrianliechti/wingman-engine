// Rotate at the logical token position but store in a distinct physical
// row for every node. Softmax sees only the prefix and that node's path.
kernel void wm_attention_tree_rope(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                         device const float *gain [[buffer(2)]], constant wm_params &args [[buffer(4)]],
                         constant wm_tree &tree [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_threadgroup]]) {
    wm_params p=args;
    uint t=group.y;
    p.position+=t;
    wm_rope_at(out+t*p.outStep,x+t*p.xStep,gain,p,group.x,lane,p.origin+tree.depth[t]);
}

kernel void wm_attention_tree_softmax(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                            constant wm_params &args [[buffer(4)]], constant wm_tree &tree [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    wm_params p=args;
    uint t=group.y;
    p.position+=tree.depth[t];
    wm_attention_softmax_body(out+t*p.outStep,x+t*p.xStep,nullptr,nullptr,p,group.x,lane);
}

// Packed KV normally uses wm_attention_mix. Preserve its 32-lane reduction while
// mapping logical positions to the rows of the selected ancestors.
kernel void wm_attention_tree_packed_mix(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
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
