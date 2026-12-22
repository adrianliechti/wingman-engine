#ifdef WM_SM12_FP4
static cudaError_t wm_launch_experts_inkling(Device *d,const wm_op &op,wm_params p,const wm_op &down,wm_params q) {
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    uint experts=p.elements/(2*p.stride*p.width);
    uint slots=p.batch*q.headsPerKV;
    uint nt=experts+slots/16;
    // One workspace for either activation, plus down outputs.
    size_t packing=std::max(size_t(p.batch)*p.width,size_t(slots)*p.stride)/2;
    size_t output=size_t(slots)*q.stride;
    rc=reserve(d,sizeof(uint)*(packing+output+1)+sizeof(wm_tile)*nt);
    if (rc!=cudaSuccess) return rc;
    float *parts=(float *)(d->packed+packing);
    uint *used=d->packed+packing+output;
    wm_tile *tiles=(wm_tile *)(used+1);
    bool nv=p.format==WM_EXPERT_NVFP4;
    if (d->grouped) {
        rc=cudaMemsetAsync(used,0,sizeof(uint),stream);
        if (rc!=cudaSuccess) return rc;
        wm_experts_route_tiles<<<experts,32,0,stream>>>(used,tiles,(const float *)op.y,slots);
        if (nv) wm_launch_experts_inkling_low<true,true>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
        else wm_launch_experts_inkling_low<false,true>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
    } else {
        if (nv) wm_launch_experts_inkling_low<true,false>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
        else wm_launch_experts_inkling_low<false,false>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
    }
    return cudaSuccess;
}
#endif

static cudaError_t wm_launch_experts_grouped(Device *d,const wm_op &op,wm_params p,const wm_op &down,wm_params q) {
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    const uint experts=p.elements/((p.format==WM_MXFP4 ? 1 : 2)*p.stride*p.width);
    const uint slots=p.batch*q.headsPerKV;
    // One incomplete tile per expert bounds the gather workspace.
    uint maxTiles=experts+slots/16;
    // The down projection overwrites one packed row per token
    // with one output per selected expert.
    size_t scratch=size_t(p.width)*p.batch;
    if (scratch<size_t(q.stride)*slots) scratch=size_t(q.stride)*slots;
    size_t extra=size_t(p.stride)*maxTiles*16;
    rc=reserve(d,sizeof(uint)*(scratch+extra+1)+sizeof(wm_tile)*maxTiles);
    if (rc!=cudaSuccess) return rc;
    float *parts=(float *)d->packed;
    uint *hidden=d->packed+scratch;
    uint *used=hidden+extra;
    wm_tile *tiles=(wm_tile *)(used+1);
    const float *choices=(const float *)op.y;
    rc=cudaMemsetAsync(used,0,sizeof(uint),stream);
    if (rc!=cudaSuccess) return rc;
    wm_experts_route_tiles<<<experts,32,0,stream>>>(used,tiles,choices,slots);
    switch (p.format) {
    case 4:
        wm_launch_experts_tensor<4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    case 8:
        wm_launch_experts_tensor<8>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    case 1:
        wm_launch_experts_tensor<1>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    case WM_EXPERT_NVFP4:
        wm_launch_experts_tensor<WM_EXPERT_NVFP4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    case WM_MXFP8:
        wm_launch_experts_tensor<WM_MXFP8>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    case WM_MXFP4:
        wm_launch_experts_tensor<WM_MXFP4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
        break;
    }
    wm_experts_tile_reduce<<<dim3((q.stride+127)/128,p.batch),128,0,stream>>>((float *)down.out,parts,choices,q);
    return cudaSuccess;
}

static Launch wm_launch_experts(Device *d,const wm_op *ops,int count,wm_params p) {
    const wm_op &op=ops[0];
    bool inkling=p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8;
    if (op.kind==EXPERTS_PROJECT_IN && count>=2 && ops[1].kind==EXPERTS_PROJECT_OUT && ops[1].params.format==p.format &&
        p.stride%64==0 && p.width%64==0) {
        const wm_op &down=ops[1];
        wm_params q=wm_batch(&down,p.position,p.batch);
#ifdef WM_SM12_FP4
        // On GB10 packing becomes faster at 512 rows.
        if (inkling && d->fp4 && p.batch>=512) return {2,wm_launch_experts_inkling(d,op,p,down,q)};
#endif
        if (d->grouped && p.batch>=64 &&
            (p.format==1 || p.format==4 || p.format==8 || p.format==WM_MXFP4 || inkling))
            return {2,wm_launch_experts_grouped(d,op,p,down,q)};
    }
#ifdef WM_SM12_FP4
    if (inkling && d->tensor) {
        if (p.format==WM_EXPERT_NVFP4) wm_launch_experts_inkling_project<true>(d->stream,op,p);
        else wm_launch_experts_inkling_project<false>(d->stream,op,p);
        return {1};
    }
#endif
    return {};
}
