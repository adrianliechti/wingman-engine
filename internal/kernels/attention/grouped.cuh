// Jina sends an entire tile of queries and the contiguous KV history
// through ATTENTION_GROUPED. Convert its layout to the causal prefill kernel.
static Launch wm_launch_attention_grouped(Device *d,const wm_op &op,wm_params p) {
    if (CUDART_VERSION>=12000 && d->tensor && d->attention && p.bidirectional && !p.window && p.width<=128)
        return {1,p.width<=64 ? wm_launch_attention_image<64>(d,op,p) : p.width<=80 ? wm_launch_attention_image<80>(d,op,p) :
            p.width<=96 ? wm_launch_attention_image<96>(d,op,p) : wm_launch_attention_image<128>(d,op,p)};
    if (CUDART_VERSION<12000 || !d->tensor || !d->attention || !d->affineHalf ||
        p.bidirectional || p.width!=128 || p.headsPerKV!=2 || p.slots%2 ||
        p.stride!=p.slots/2*128 || p.queryScale!=0.08838834764831845f ||
        p.elements<WM_FUSED_MIN || p.state<p.elements || p.state>WM_FUSED_LIMIT) return {};
    p.groups=p.slots;
    p.slots=0;
    p.batch=p.elements;
    p.position=p.state-p.batch;
    p.xStep=p.groups*128;
    cudaError_t rc=reserve(d,size_t(p.state)*p.stride*sizeof(float));
    if (rc!=cudaSuccess) return {1,rc};
    auto data=(uint2 *)d->packed;
    dim3 pack((p.state+7)/8,p.groups/2);
    wm_attention_flash_pack<128><<<pack,256,0,d->stream>>>(
        data,(const float *)op.y,(const float *)op.weight,p,0,p.state);
    wm_attention_flash<128,0,false,true><<<dim3((p.batch+31)/32,p.groups),dim3(32,4),0,d->stream>>>(
        (float *)op.out,(const float *)op.x,data,nullptr,p,0,p.state,p.xStep);
    return {1,cudaGetLastError()};
}
