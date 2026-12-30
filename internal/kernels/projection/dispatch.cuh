// Each engine binds a single target and drafter. Keep their product
// on the device and skip this allocation for single-token proposals.
static cudaError_t wm_launch_projection_dspark(Device *d,const wm_op *ops,uint drafts) {
    const wm_op &h=ops[0], &add=ops[1], &v=ops[2];
    uint pitch=v.params.elements/2304, index=h.params.iteration-1;
    if (!d->folded) {
        cudaError_t rc=reserve(d,257*2304*sizeof(float));
        if (rc!=cudaSuccess) return rc;
        rc=cudaMalloc(&d->folded,size_t(257+7)*pitch*sizeof(float));
        if (rc!=cudaSuccess) return rc;
        float *transposed=(float *)d->packed;
        wm_draft_dspark_transpose<<<dim3(9,257),256,0,d->stream>>>(transposed,(const uint *)h.weight,(const float *)add.y);
        wm_params init={};
        init.batch=257;
        init.width=init.xStep=2304;
        init.format=1;
        init.groups=init.outStep=pitch;
        init.elements=v.params.elements;
        wm_launch_projection_tensor<1>(d->stream,d->folded,transposed,(const uint *)v.weight,init,d->l2);
    }
    float *base=d->folded+257*pitch;
    if (!index) {
        wm_op all=v;
        all.x=(float *)add.x+4608;
        all.out=base;
        wm_params p=v.params;
        p.first=p.stride=0;
        p.batch=drafts;
        p.groups=v.groups;
        p.xStep=4608;
        p.outStep=pitch;
        wm_launch_projection_inkling_mv(d->stream,all,p);
    }
    wm_draft_dspark_correct<<<(v.groups+255)/256,256,0,d->stream>>>((float *)v.out,base+index*pitch,d->folded,
        (const float *)h.x,pitch,v.groups);
    return cudaGetLastError();
}

#ifdef WM_SM12_FP4
static cudaError_t wm_launch_projection_muse_fp4(Device *d,const wm_op &op,wm_params p) {
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    size_t capacity=size_t(p.width)*p.batch/16*9;
    rc=reserve(d,capacity);
    if (rc!=cudaSuccess) return rc;
    const uint *w=(const uint *)op.weight;
    wm_projection_pack_fp4<<<dim3((p.width+511)/512,p.batch),128,0,stream>>>(d->packed,(const float *)op.x,w,p);
    if (p.batch==1)
        wm_projection_nvfp4_dot<1><<<p.groups/4,dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.verify || op.decodeRows)
        wm_projection_nvfp4_dot<4><<<dim3(p.groups/4,(p.batch+3)/4),dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.batch<=8)
        wm_projection_dense_nvfp4<1><<<p.groups/64,dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.batch>=48 && p.groups%128==0 && p.width%256==0)
        wm_projection_nvfp4_tile<<<dim3((p.batch+63)/64,p.groups/128),256,0,stream>>>((float *)op.out,d->packed,w,p);
    else
        wm_projection_dense_nvfp4<4><<<dim3(p.groups/64,(p.batch+31)/32),dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    return cudaSuccess;
}
#endif

// Adjacent projections such as Qwen's QKV and Z, or the two halves of
// an MLP, can consume one rounded input. Only reuse a matching layout
// within this dispatch, before any other operation can reuse the scratch.
static bool wm_projection_share_half(const wm_op &op,const wm_op &next,wm_params p,wm_params q) {
    return !next.output && op.out!=op.x && next.x==op.x && p.position+p.batch>next.minPosition &&
        !q.first && !q.verify && !q.iteration && q.format==p.format && q.calibrated==p.calibrated &&
        q.width==p.width && q.batch==p.batch && q.xStep==p.xStep && q.kvBits==p.kvBits &&
        (q.stride ? q.stride : q.outStep)%8==0 && wm_wide_projection(q);
}

static Launch wm_launch_projection_prompt(Device *d,const wm_op *ops,int count,wm_params p) {
    const wm_op &op=*ops;
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    const float *a=(const float *)op.x;
    const uint *w=(const uint *)op.weight;
    float *out=(float *)op.out;
    // At low KV precision, small differences in the activations can
    // round a value to the adjacent integer code. Keep narrow affine
    // reductions in FP32 before the cache is quantized.
    bool narrow=(p.format==4 || p.format==8) && (p.kvBits==4 || p.kvBits==8) && p.width<256;
    if (!d->tensor || narrow || (p.format==WM_NVFP4 && p.kvBits==4) || p.xStep%4 ||
            (p.stride ? p.stride : p.outStep)%8) {
        dim3 blocks(p.groups/64,(p.batch+31)/32);
        wm_projection_dense_mm<<<blocks,128,0,stream>>>(out,a,w,p);
    } else if ((p.format==4 || p.format==8 || p.format==1) && p.batch>=48 && wm_can_project_streams(&op,count)) {
        const wm_op &mix=ops[1];
        dim3 blocks(64,(p.batch+63)/64);
        auto result=(float *)mix.out;
        auto norm=(const float *)mix.x;
        if (p.format==4) wm_launch_projection_tensor_product<4,2,false,true>(stream,blocks,result,a,w,p,false,norm);
        else if (p.format==8) wm_launch_projection_tensor_product<8,2,false,true>(stream,blocks,result,a,w,p,false,norm);
        else wm_launch_projection_tensor_product<1,2,false,true>(stream,blocks,result,a,w,p,false,norm);
        return {2};
    } else if (p.format==1 && !p.stride && p.batch>=512 && p.width>=2048 && p.groups>=4096) {
        rc=reserve(d,size_t(p.batch)*p.width*sizeof(uint));
        if (rc!=cudaSuccess) return {1,rc};
        wm_launch_projection_bf16_tile(stream,out,a,w,p,d->packed);
    } else if ((p.format==WM_FRACTIONAL || (p.format==WM_NVFP4 && !d->museCalibrated()) ||
                (d->affineHalf && (p.format==4 || p.format==8) && p.width>=512)) &&
               wm_wide_projection(p) && (!p.kvBits || p.kvBits==32)) {
        rc=reserve(d,size_t(p.batch)*p.width*sizeof(__half));
        if (rc!=cudaSuccess) return {1,rc};
        auto packed=reinterpret_cast<uint4 *>(d->packed);
        wm_projection_prepare_half<<<dim3((p.width+2047)/2048,p.batch),256,0,stream>>>(packed,a,p);
        wm_launch_projection_half(stream,out,packed,w,p,d->l2);
        if (count>=2 && p.streams<=1 && ops[1].kind==PROJECTION_DENSE) {
            const wm_op &next=ops[1];
            wm_params q=wm_batch(&next,p.position,p.batch);
            if (wm_projection_share_half(op,next,p,q)) {
                wm_launch_projection_half(stream,(float *)next.out,packed,(const uint *)next.weight,q,d->l2);
                return {2};
            }
        }
    } else if (p.format==WM_NVFP4) {
        // Rounding a calibrated MLP input to FP4 can magnify
        // small changes in the preceding attention projections.
        wm_launch_projection_tensor<WM_NVFP4>(stream,out,a,w,p,d->l2);
    } else if (p.format==4) {
        wm_launch_projection_tensor<4>(stream,out,a,w,p,d->l2);
    } else if (p.format==8) {
        wm_launch_projection_tensor<8>(stream,out,a,w,p,d->l2);
    } else if (p.format==WM_FRACTIONAL) {
        wm_launch_projection_tensor<WM_FRACTIONAL>(stream,out,a,w,p,d->l2);
    } else {
        wm_launch_projection_tensor<1>(stream,out,a,w,p,d->l2);
    }
    return {1};
}

// Muse's gate scratch is consumed only by its down projection. Pack
// that input directly when the projection already uses the FP16 path.
static Launch wm_launch_projection_muse_gate(Device *d,const wm_op *ops,int count,wm_params p) {
    if (count<2 || ops[1].kind!=PROJECTION_DENSE || !d->tensor || p.batch<48 || p.verify || p.first ||
        p.width%32 || p.xStep!=p.width || p.yStep!=p.width || p.outStep!=p.width) return {};
    const wm_op &gate=ops[0], &down=ops[1];
    if (gate.out!=gate.x || down.x!=gate.out || down.out==gate.out || down.output || down.minPosition)
        return {};
    wm_params q=wm_batch(&down,p.position,p.batch);
    if (q.format!=WM_FRACTIONAL && (q.format!=WM_NVFP4 || d->museFP4(q))) return {};
    if (q.verify || q.stride || q.batch!=p.batch || q.width!=p.width || q.xStep!=q.width ||
        q.outStep%8 || (q.kvBits && q.kvBits!=32) || !wm_wide_projection(q)) return {};
    cudaError_t rc=reserve(d,size_t(p.batch)*p.width*sizeof(__half));
    if (rc!=cudaSuccess) return {1,rc};
    auto packed=reinterpret_cast<uint4 *>(d->packed);
    wm_projection_prepare_half<true><<<dim3((p.width+2047)/2048,p.batch),256,0,d->stream>>>(
        packed,(const float *)gate.x,p,(const float *)gate.y);
    wm_launch_projection_half(d->stream,(float *)down.out,packed,(const uint *)down.weight,q,d->l2);
    return {2};
}

static Launch wm_launch_projection(Device *d,const wm_op *ops,int count,wm_params p,int n) {
    const wm_op &op=*ops;
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    if (p.iteration && n>2 && n<=8 && d->tensor && count>=3 && wm_draft_dspark_can_fold(&op))
        return {3,wm_launch_projection_dspark(d,&op,n-1)};
    if (p.format==1 && p.batch<=8 && !(p.xStep%4) && !(p.width%4) &&
        (p.width==2304 || p.groups==2304 || (p.width==4608 && p.groups==64))) {
        wm_launch_projection_inkling_mv(stream,op,p);
        return {1};
    }
#ifdef WM_SM12_FP4
    if (d->museFP4(p) && p.calibrated && p.format==WM_NVFP4 && !p.stride && p.groups%64==0 && p.width%64==0)
        return {1,wm_launch_projection_muse_fp4(d,op,p)};
#endif
    // Seven DFlash proposals plus the anchor fill one decode tile.
    // Only the assistant graph ends in edge scores. An eight-token
    // target prompt must keep its usual prefill reduction.
    bool masked=p.batch==8 && (p.format==WM_FRACTIONAL || p.format==WM_NVFP4) &&
                p.xStep%4==0 && ops[count-1].kind==DRAFT_DFLASH_EDGES;
    // Independent sessions also keep the single-token reduction.
    bool decode=p.batch<8 || op.decodeRows || masked;
    if (!decode && p.groups%64==0 && p.width%32==0) {
        if (p.format==0 || p.format==2) {
            wm_projection_dense_mm<<<dim3(p.groups/64,(p.batch+31)/32),128,0,stream>>>(
                (float *)op.out,(const float *)op.x,(const uint *)op.weight,p);
            return {1};
        }
        if (!p.verify && (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==1 || p.format==WM_NVFP4))
            return wm_launch_projection_prompt(d,ops,count,p);
    }
    // The shared BF16 tile launches one block per four output channels.
    // For narrow projections keep the token dimension in the grid so
    // three to eight rows can fill the device. Voxtral projects four
    // audio frames or six acoustic rows together in ordinary decoding.
    bool wideRows=(op.decodeRows>2 || (!p.first && !p.verify && (p.batch==4 || p.batch==6))) &&
                  p.batch<=8 && !p.stride && p.groups>512;
    if (p.format==1 && p.batch>=256 && p.width==2048 && !p.first && !p.stride && !p.verify &&
        (p.groups==32 || p.groups==1)) {
        dim3 blocks(p.groups==32 ? 4 : 1,(p.batch+7)/8);
        auto out=(float *)op.out;
        auto x=(const float *)op.x;
        auto w=(const uint *)op.weight;
        if (p.groups==32)
            wm_projection_bf16_narrow<8,2><<<blocks,dim3(32,4),0,stream>>>(out,x,w,p);
        else
            wm_projection_bf16_narrow<1,8><<<blocks,32,0,stream>>>(out,x,w,p);
    } else if (decode && p.format==1 && p.width==8192 && p.groups==4 && !p.stride) {
        wm_projection_bf16_gate<<<dim3(4,p.batch),256,0,stream>>>((float *)op.out,(const float *)op.x,
            (const uint *)op.weight,p);
    } else if ((p.batch==2 || wideRows) && p.format==1 && p.width%32==0 && p.groups%4==0) {
        auto out=(float *)op.out;
        auto x=(const float *)op.x;
        auto w=(const uint *)op.weight;
        if (p.batch==2)
            wm_projection_bf16_rows<2><<<p.groups/4,dim3(32,4),0,stream>>>(out,x,w,p);
        else if (p.batch<=4)
            wm_projection_bf16_rows<4><<<p.groups/4,dim3(32,4),0,stream>>>(out,x,w,p);
        else
            wm_projection_bf16_rows<8><<<p.groups/4,dim3(32,4),0,stream>>>(out,x,w,p);
    } else if (d->museInt24 && p.format==WM_FRACTIONAL &&
               p.batch<=16 && !p.stride && p.groups>=512 && p.groups%16==0 &&
               p.width%256==0 && p.xStep%4==0) {
        rc=reserve(d,sizeof(wm_s24_block)*(p.width/256)*((p.batch+7)/8));
        if (rc!=cudaSuccess) return {1,rc};
        wm_launch_projection_muse_int24(stream,op,p,reinterpret_cast<wm_s24_block *>(d->packed));
    } else if ((p.verify || decode) && p.groups%4==0 && p.width%8==0 && p.xStep%4==0 &&
               (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==WM_NVFP4)) {
        if (p.format==WM_FRACTIONAL) wm_launch_projection_mv<WM_FRACTIONAL>(stream,op,p);
        else if (p.format==WM_NVFP4) wm_launch_projection_mv<WM_NVFP4>(stream,op,p);
        else if (p.format==8) wm_launch_projection_mv<8>(stream,op,p);
        else wm_launch_projection_mv<4>(stream,op,p);
    } else return {};
    return {1};
}
