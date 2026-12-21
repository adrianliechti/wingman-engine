// Each engine binds a single target and drafter. Keep their product
// on the device and skip this allocation for single-token proposals.
static cudaError_t dsProject(Device *d,const wm_op *ops,uint drafts) {
    const wm_op &h=ops[0], &add=ops[1], &v=ops[2];
    uint pitch=v.params.elements/2304, index=h.params.iteration-1;
    if (!d->folded) {
        cudaError_t rc=reserve(d,257*2304*sizeof(float));
        if (rc!=cudaSuccess) return rc;
        rc=cudaMalloc(&d->folded,size_t(257+7)*pitch*sizeof(float));
        if (rc!=cudaSuccess) return rc;
        float *transposed=(float *)d->packed;
        wm_ds_transpose<<<dim3(9,257),256,0,d->stream>>>(transposed,(const uint *)h.weight,(const float *)add.y);
        wm_params init={};
        init.batch=257;
        init.width=init.xStep=2304;
        init.format=1;
        init.groups=init.outStep=pitch;
        init.elements=v.params.elements;
        wm_run_tensor<1>(d->stream,d->folded,transposed,(const uint *)v.weight,init,d->l2);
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
        wm_ink_run_mv(d->stream,all,p);
    }
    wm_ds_correct<<<(v.groups+255)/256,256,0,d->stream>>>((float *)v.out,base+index*pitch,d->folded,
        (const float *)h.x,pitch,v.groups);
    return cudaGetLastError();
}

#ifdef WM_SM12_FP4
static cudaError_t wm_muse_fp4(Device *d,const wm_op &op,wm_params p) {
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    size_t capacity=size_t(p.width)*p.batch/16*9;
    rc=reserve(d,capacity);
    if (rc!=cudaSuccess) return rc;
    const uint *w=(const uint *)op.weight;
    wm_cuda_pack_fp4<<<dim3((p.width+511)/512,p.batch),128,0,stream>>>(d->packed,(const float *)op.x,w,p);
    if (p.batch==1)
        wm_cuda_nv_dot<1><<<p.groups/4,dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.verify)
        wm_cuda_nv_dot<4><<<dim3(p.groups/4,(p.batch+3)/4),dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.batch<=8)
        wm_cuda_nvfp4<1><<<p.groups/64,dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    else if (p.batch>=48 && p.groups%128==0 && p.width%256==0)
        wm_cuda_nv_tile<<<dim3((p.batch+63)/64,p.groups/128),256,0,stream>>>((float *)op.out,d->packed,w,p);
    else
        wm_cuda_nvfp4<4><<<dim3(p.groups/64,(p.batch+31)/32),dim3(32,4),0,stream>>>((float *)op.out,d->packed,w,p);
    return cudaSuccess;
}
#endif

static Launch wm_project_prompt(Device *d,const wm_op *ops,int count,wm_params p) {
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
        wm_cuda_mm<<<blocks,128,0,stream>>>(out,a,w,p);
    } else if ((p.format==4 || p.format==8 || p.format==1) && p.batch>=48 && p.width==256 && p.groups==8192 && !p.stride && count>=2 &&
               ops[1].kind==Q_MIX_STREAMS && ops[1].y==op.out && ops[1].params.stride==4 &&
               ops[1].params.width==2048 && ops[1].params.outStep==2048 && ops[1].params.xStep==8192) {
        const wm_op &mix=ops[1];
        dim3 blocks(64,(p.batch+63)/64);
        if (p.format==4)
            wm_cuda_tensor<4,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
        else if (p.format==8)
            wm_cuda_tensor<8,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
        else
            wm_cuda_tensor<1,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
        return {2};
    } else if (p.format==1 && !p.stride && p.batch>=512 && p.width>=2048 && p.groups>=4096) {
        rc=reserve(d,size_t(p.batch)*p.width*sizeof(uint));
        if (rc!=cudaSuccess) return {1,rc};
        wm_run_bf_tile(stream,out,a,w,p,d->packed);
    } else if ((p.format==WM_FRACTIONAL || (p.format==WM_NVFP4 && !d->museCalibrated()) ||
                (d->affineHalf && (p.format==4 || p.format==8) && p.width>=512)) &&
               wm_wide_projection(p) && (!p.kvBits || p.kvBits==32)) {
        rc=reserve(d,size_t(p.batch)*p.width*sizeof(__half));
        if (rc!=cudaSuccess) return {1,rc};
        wm_run_half(stream,out,a,w,p,d->l2,d->packed);
    } else if (p.format==WM_NVFP4) {
        // Rounding a calibrated MLP input to FP4 can magnify
        // small changes in the preceding attention projections.
        wm_run_tensor<WM_NVFP4>(stream,out,a,w,p,d->l2);
    } else if (p.format==4) {
        wm_run_tensor<4>(stream,out,a,w,p,d->l2);
    } else if (p.format==8) {
        wm_run_tensor<8>(stream,out,a,w,p,d->l2);
    } else if (p.format==WM_FRACTIONAL) {
        wm_run_tensor<WM_FRACTIONAL>(stream,out,a,w,p,d->l2);
    } else {
        wm_run_tensor<1>(stream,out,a,w,p,d->l2);
    }
    return {1};
}

static Launch wm_launch_projection(Device *d,const wm_op *ops,int count,wm_params p,int n) {
    const wm_op &op=*ops;
    cudaStream_t stream=d->stream;
    cudaError_t rc;
    if (p.iteration && n>2 && n<=8 && d->tensor && count>=3 && wm_ds_can_fold(&op))
        return {3,dsProject(d,&op,n-1)};
    if (p.format==1 && p.batch<=8 && !(p.xStep%4) && !(p.width%4) &&
        (p.width==2304 || p.groups==2304 || (p.width==4608 && p.groups==64))) {
        wm_ink_run_mv(stream,op,p);
        return {1};
    }
#ifdef WM_SM12_FP4
    if (d->museFP4(p) && p.calibrated && p.format==WM_NVFP4 && !p.stride && p.groups%64==0 && p.width%64==0)
        return {1,wm_muse_fp4(d,op,p)};
#endif
    if (p.batch>=8 && p.groups%64==0 && p.width%32==0) {
        if (p.format==0 || p.format==2) {
            wm_cuda_mm<<<dim3(p.groups/64,(p.batch+31)/32),128,0,stream>>>(
                (float *)op.out,(const float *)op.x,(const uint *)op.weight,p);
            return {1};
        }
        if (!p.verify && (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==1 || p.format==WM_NVFP4))
            return wm_project_prompt(d,ops,count,p);
    }
    if (p.batch<8 && p.format==1 && p.width==8192 && p.groups==4 && !p.stride) {
        wm_cuda_bf_gate<<<dim3(4,p.batch),256,0,stream>>>((float *)op.out,(const float *)op.x,
            (const uint *)op.weight,p);
    } else if (p.batch==2 && p.format==1 && p.width%32==0 && p.groups%4==0) {
        wm_cuda_bf_pair<<<p.groups/4,dim3(32,4),0,stream>>>((float *)op.out,(const float *)op.x,
            (const uint *)op.weight,p);
    } else if (d->museInt24 && p.format==WM_FRACTIONAL &&
               p.batch<=16 && !p.stride && p.groups>=512 && p.groups%16==0 &&
               p.width%256==0 && p.xStep%4==0) {
        rc=reserve(d,sizeof(wm_s24_block)*(p.width/256)*((p.batch+7)/8));
        if (rc!=cudaSuccess) return {1,rc};
        wm_launch_s24(stream,op,p,reinterpret_cast<wm_s24_block *>(d->packed));
    } else if ((p.verify || p.batch<8) && p.groups%4==0 && p.width%8==0 && p.xStep%4==0 &&
               (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==WM_NVFP4)) {
        if (p.format==WM_FRACTIONAL) wm_run_mv<WM_FRACTIONAL>(stream,op,p);
        else if (p.format==WM_NVFP4) wm_run_mv<WM_NVFP4>(stream,op,p);
        else if (p.format==8) wm_run_mv<8>(stream,op,p);
        else wm_run_mv<4>(stream,op,p);
    } else return {};
    return {1};
}
