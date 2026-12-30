// Inkling shares one KV head across three query heads. Its relative
// bias and sink require a separate causal attention specialization.
static bool wm_can_fuse_inkling(const Device *d,const wm_op *score,wm_params p) {
    const wm_op &norm=score[1], &mix=score[2];
    return CUDART_VERSION>=12000 && d->tensor && d->attention && d->affineHalf &&
        !p.verify && !p.bidirectional && !p.indexed && !p.kvBits && p.batch>=WM_FUSED_MIN &&
        p.position+p.batch<=WM_FUSED_LIMIT && p.width==128 && p.headsPerKV==3 &&
        p.groups%3==0 && p.stride==p.groups/3*128 && p.xStep==p.groups*128 &&
        norm.kind==ATTENTION_INKLING_SOFTMAX && norm.params.width==16 && norm.params.xStep==p.groups*16 &&
        norm.params.yStep==p.groups && norm.groups==p.groups && norm.out==score->out &&
        norm.params.slots==p.slots && norm.params.window==p.window &&
        mix.kind==ATTENTION_MIX && mix.x==norm.out && mix.params.width==p.width &&
        mix.groups==p.groups*128 && mix.params.stride==p.stride &&
        mix.params.slots==p.slots && mix.params.window==p.window &&
        mix.params.headsPerKV==p.headsPerKV && !mix.params.kvBits &&
        mix.out!=score->x && mix.out!=norm.x && mix.out!=norm.y;
}

// Only fuse a causal ATTENTION_SCORE -> ATTENTION_SOFTMAX -> ATTENTION_MIX with matching KV layouts.
static bool wm_attention_triplet(const wm_op *ops,int j,int count,wm_params p) {
    if (p.bidirectional || p.kvBits || j+2>=count ||
        !p.headsPerKV || p.headsPerKV%8 || p.groups%p.headsPerKV ||
        p.stride!=p.groups/p.headsPerKV*p.width || p.xStep%4) return false;
    const wm_op &score=ops[j], &norm=ops[j+1], &mix=ops[j+2];
    return !score.output && norm.kind==ATTENTION_SOFTMAX && mix.kind==ATTENTION_MIX && score.x!=mix.out &&
        norm.groups==p.groups && mix.groups==p.groups*p.width &&
        norm.x==score.out && norm.out==norm.x && mix.x==norm.out &&
        mix.params.window==p.window && mix.params.slots==p.slots && !mix.params.kvBits &&
        mix.params.width==p.width && mix.params.stride==p.stride &&
        mix.params.headsPerKV==p.headsPerKV;
}

// The two Muse KV heads use 1 KiB of temporary FP16 keys and values
// per position. Bound this workspace at 256 MiB for the 30B model.
static constexpr uint musePromptLimit=262144;

// The tensor path requires movmatrix support and a single shared key for
// each group of eight heads. Keep small batches and verification in FP32.
static bool wm_can_fuse_attention(const Device *d,const wm_op *ops,int j,int count,wm_params p) {
    if (CUDART_VERSION<12000 || !d->tensor || !d->attention || p.verify || p.batch<WM_FUSED_MIN ||
        !wm_attention_triplet(ops,j,count,p)) return false;
    if (p.width==128 && !p.indexed && p.headsPerKV==16) {
        if (p.position+p.batch>musePromptLimit) return false;
        // Match the separate FP32 reductions in calibrated Muse. The
        // first 64 positions use the ordinary short decode reduction.
        return !d->museCalibrated() || (p.window && p.window<=2048 && p.position>=64);
    }
    if (p.position+p.batch>WM_FUSED_LIMIT || p.width!=256 || !d->affineHalf || !p.format) return false;
    if (p.indexed==WM_BLOCK_MASK) return j>0 && wm_qwen_triplet(ops+j,0);
    return !p.indexed || (p.indexed==WM_SELECTED_KEYS && p.window && p.wStep>=p.window);
}

template<uint D>
static cudaError_t wm_launch_attention_flash(Device *d,const wm_op *score,wm_params p) {
    const wm_op &mix=score[2];
    unsigned first=!p.indexed && p.window && p.position+1>p.window ? p.position+1-p.window : 0;
    unsigned keys=p.position+p.batch-first, heads=p.groups/p.headsPerKV;
    cudaError_t rc=reserve(d,size_t(keys)*heads*D*sizeof(float));
    if (rc!=cudaSuccess) return rc;

    auto data=(uint2 *)d->packed;
    cudaStream_t stream=d->stream;
    const float *q=(const float *)score->x;
    float *out=(float *)mix.out;
    unsigned step=mix.params.outStep;
    if (D==128 && p.headsPerKV==16 && !p.indexed && step%2==0) {
        wm_launch_attention_muse_prefill(stream,out,q,(const float *)score->y,(const float *)mix.y,data,p,first,keys,step);
        return cudaGetLastError();
    }
    dim3 pack((keys*(D/4)+255)/256,heads);
    wm_attention_flash_pack<D><<<pack,256,0,stream>>>(data,(const float *)score->y,(const float *)mix.y,p,first,keys);
    dim3 blocks((p.batch+3)/4,p.groups/8), threads(32,4);
    if (D==128 && score[1].kind==ATTENTION_INKLING_SOFTMAX) {
        const wm_op &norm=score[1];
        wm_relative rel={(const float *)norm.x,(const float *)norm.y,(const float *)norm.weight,norm.params.stride};
        wm_attention_flash<128,0,true><<<dim3((p.batch+31)/32,p.groups),threads,0,stream>>>(out,q,data,nullptr,p,first,keys,step,rel);
    } else if (D==256 && p.indexed==WM_BLOCK_MASK && p.position+p.batch>WM_QWEN_BUDGET) {
        wm_attention_flash<D,WM_BLOCK_MASK><<<blocks,threads,0,stream>>>(
            out,q,data,(const float *)score->weight,p,first,keys,step);
    } else if (D==256 && p.indexed==WM_SELECTED_KEYS) {
        wm_attention_flash<D,WM_SELECTED_KEYS><<<blocks,threads,0,stream>>>(
            out,q,data,(const float *)score->weight,p,first,keys,step);
    } else {
        wm_attention_flash<D,0><<<blocks,threads,0,stream>>>(out,q,data,nullptr,p,first,keys,step);
    }
    return cudaGetLastError();
}

// The tree uses the same reduction order as ordinary decoding. Its only
// difference is the physical KV row to visit for each ancestor.
template<bool Tree>
static void wm_launch_attention_gqa(cudaStream_t stream,const wm_op &op,wm_params p,const wm_tree *tree) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x, *y=(const float *)op.y;
    if (op.kind==ATTENTION_SCORE) {
        wm_launch_gqa_score<Tree>(stream,out,x,y,p,tree);
        return;
    }
    // Keep the original short-prefix reduction for FP4 prefill.
    uint start=p.position>=64 ? 0 : ((64-p.position+31)/32)*32;
    if (start>p.batch) start=p.batch;
    if (start) wm_attention_mix<<<dim3(p.groups,start),32,0,stream>>>(out,x,y,(const uint *)op.weight,p,nullptr);
    if (start<p.batch) {
        p.position+=start;
        out+=start*p.outStep;
        x+=start*p.xStep;
        if (p.batch==1)
            wm_attention_mix_decode_gqa<Tree,1><<<dim3(p.groups/128,2),dim3(32,8),0,stream>>>(out,x,y,p,tree);
        else {
            dim3 blocks(p.groups/256,2,p.batch-start);
            wm_attention_mix_decode_gqa<Tree><<<blocks,dim3(32,8),0,stream>>>(out,x,y,p,tree);
        }
    }
}

// The block list and softmax reduction are independent of KV storage.
// Specialize the two cache reads so the FP32 path keeps vector loads.
template<uint Bits>
static void wm_launch_attention_compact(cudaStream_t stream,const wm_op *ops,wm_params p) {
    const wm_op &op=*ops;
    const wm_op &norm=ops[1], &mix=ops[2];
    wm_params softmax=wm_batch(&norm,p.position,p.batch), values=wm_batch(&mix,p.position,p.batch);
    softmax.decode=values.decode=p.decode;
    p.outStep=std::min(p.outStep,p.groups*WM_QWEN_COMPACT);
    softmax.outStep=softmax.xStep=values.xStep=p.outStep;
    const float *list=(const float *)op.weight;
    bool decode=p.verify || p.batch<16;
    if (decode)
        wm_attention_score_blocks<Bits><<<dim3(WM_QWEN_BUDGET/4+1,p.groups/8,p.batch),dim3(32,4),0,stream>>>(
            (float *)op.out,(const float *)op.x,(const float *)op.y,list,p);
    else
        wm_attention_score_selected<false,Bits><<<dim3(WM_QWEN_BUDGET/64+1,p.groups/8,p.batch),dim3(32,2),0,stream>>>(
            (float *)op.out,(const float *)op.x,(const float *)op.y,list,p.wStep,p);
    wm_attention_softmax_block<9,true><<<dim3(p.groups,p.batch),256,0,stream>>>((float *)norm.out,(const float *)norm.x,
        softmax,list,p.wStep);
    if (decode) {
        values.wStep=p.wStep;
        wm_attention_mix_decode<WM_COMPACT_BLOCKS><<<dim3(values.groups/32,p.batch),dim3(32,8),0,stream>>>(
            (float *)mix.out,(const float *)mix.x,(const float *)mix.y,values,list);
    } else {
        wm_attention_mix_selected<false,Bits><<<dim3(p.groups/8,p.batch),dim3(32,2),0,stream>>>(
            (float *)mix.out,(const float *)mix.x,(const float *)mix.y,list,p.wStep,values);
    }
}

// Selection owns the list and all three consumers. Only flash attention
// can cross the budget within a batch. Other crossing batches and a
// stand-alone selection operation still need the dense mask.
static Launch wm_launch_attention_blocks(Device *d,const wm_op *ops,int count,wm_params p,const uint2 *cutoffs=nullptr) {
    if (p.position+p.batch<=p.stride*4) return {};
    const wm_op &select=ops[0];
    float *out=(float *)select.out;
    const float *scores=(const float *)select.x;
    if (count>=4 && wm_qwen_triplet(ops+1,1)) {
        const wm_op *score=ops+1;
        wm_params s=wm_batch(score,p.position,p.batch);
        s.decode=p.decode;
        bool fused=wm_can_fuse_attention(d,ops,1,count,s);
        if (fused || p.position>=WM_QWEN_BUDGET) {
            wm_attention_select_radix<true,true><<<p.batch,256,0,d->stream>>>(out,scores,p,cutoffs);
            if (fused) return {4,wm_launch_attention_flash<256>(d,score,s)};
            switch (s.kvBits) {
            case 4: wm_launch_attention_compact<4>(d->stream,score,s); break;
            case 8: wm_launch_attention_compact<8>(d->stream,score,s); break;
            default: wm_launch_attention_compact<0>(d->stream,score,s); break;
            }
            return {4};
        }
    }
    wm_attention_select_radix<true><<<p.batch,256,0,d->stream>>>(out,scores,p,cutoffs);
    return {1};
}

template<bool Blocks>
static Launch wm_launch_attention_index(Device *d,const wm_op *ops,int remaining,wm_params p) {
    const wm_op &op=ops[0];
    if (p.width!=128 || p.headsPerKV!=4 || p.batch<4 || !p.stride) return {};
    uint keys=(p.position+p.batch)/(Blocks ? 4 : 1);
    if (keys<=p.stride) return {1};
    float *out=(float *)op.out;
    const float *q=(const float *)op.x, *k=(const float *)op.y, *w=(const float *)op.weight;
    // Only the ordering around the selected boundary is refined. Keep
    // standalone score requests on the original FP32 reduction.
    if (d->tensor && !p.verify && !p.first && !p.yStep && p.xStep==512 && p.batch>=64 && p.batch%8==0 &&
        remaining>=2 && !op.output && !ops[1].output && ops[1].kind==(Blocks ? ATTENTION_SELECT_BLOCKS : ATTENTION_MISTRAL_SELECT) &&
        ops[1].x==op.out && ops[1].params.stride==p.stride && ops[1].params.xStep==p.outStep) {
        size_t words=size_t(p.batch*4+keys)*128+256;
        cudaError_t rc=reserve(d,words*sizeof(uint));
        if (rc!=cudaSuccess) return {1,rc};
        const uint2 *cutoffs=wm_index_prompt<Blocks>(d->stream,out,q,k,w,p,keys,d->packed,d->l2);
        wm_params select=wm_batch(ops+1,p.position,p.batch);
        if (Blocks) {
            Launch next=wm_launch_attention_blocks(d,ops+1,remaining-1,select,cutoffs);
            return {1+next.consumed,next.status};
        }
        wm_attention_select_radix<false><<<p.batch,256,0,d->stream>>>((float *)ops[1].out,out,select,cutoffs);
        return {2};
    }
    dim3 grid((keys+7)/8,(p.batch+3)/4);
    wm_attention_index_warp<Blocks><<<grid,dim3(32,8),0,d->stream>>>(out,q,k,w,p);
    return {1};
}

// Mistral's list contains individual absolute positions. Short contexts
// and verified queries retain the ordinary per-key dot product.
static Launch wm_launch_attention_mistral(cudaStream_t stream,const wm_op &op,wm_params p) {
    const float *list=(const float *)op.weight;
    if (!p.verify && !p.kvBits && p.batch>=16 && p.width==256 && p.headsPerKV==16 && p.stride==256) {
        if (op.kind==ATTENTION_SCORE)
            wm_attention_score_selected<true><<<dim3((p.window+63)/64,p.groups/8,p.batch),dim3(32,2),0,stream>>>(
                (float *)op.out,(const float *)op.x,(const float *)op.y,list,p.wStep,p);
        else
            wm_attention_mix_selected<true><<<dim3(p.groups/2048,p.batch),dim3(32,2),0,stream>>>(
                (float *)op.out,(const float *)op.x,(const float *)op.y,list,p.wStep,p);
        return {1};
    }
    if (op.kind!=ATTENTION_MIX || p.position<64 || p.width%32) return {};
    wm_attention_mix_decode<WM_SELECTED_KEYS><<<dim3(p.groups/32,p.batch),dim3(32,8),0,stream>>>(
        (float *)op.out,(const float *)op.x,(const float *)op.y,p,list);
    return {1};
}

static Launch wm_launch_attention_muse_window(cudaStream_t stream,const wm_op *score,wm_params p,const wm_tree *tree) {
    const wm_op &mix=score[2];
    dim3 grid(p.groups/4,p.batch), threads(32,8);
    if (tree) wm_attention_window<true><<<grid,threads,0,stream>>>(
        (float *)mix.out,(const float *)score->x,(const float *)score->y,(const float *)mix.y,p,mix.params.outStep,tree);
    else wm_attention_window<<<grid,threads,0,stream>>>(
        (float *)mix.out,(const float *)score->x,(const float *)score->y,(const float *)mix.y,p,mix.params.outStep);
    return {3};
}

static Launch wm_launch_attention_softmax(cudaStream_t stream,const wm_op *ops,int j,wm_params p,const wm_tree *tree) {
    dim3 grid(p.groups,p.batch);
    float *out=(float *)ops[j].out;
    const float *x=(const float *)ops[j].x;
    uint end=p.position+p.batch;
    if ((p.verify || p.batch==1) && !p.bidirectional && !p.window && end>2048 && p.width==128 && j && ops[j-1].kind==ATTENTION_SCORE &&
        ops[j-1].params.headsPerKV==16 && !ops[j-1].params.indexed) {
        wm_attention_softmax_long<<<grid,end>8192 ? 1024 : 512,0,stream>>>(out,x,p,tree);
    } else if (tree) {
        wm_attention_tree_softmax<<<grid,32,0,stream>>>(out,x,p,tree);
    } else {
        uint keys=p.window ? std::min(end,p.window) : end;
        if (p.verify || p.bidirectional || p.batch<8 || end<=768 || keys>8192) return {};
        if (keys<=2048) wm_attention_softmax_block<8><<<grid,256,0,stream>>>(out,x,p);
        else if (keys<=4096) wm_attention_softmax_block<16><<<grid,256,0,stream>>>(out,x,p);
        else wm_attention_softmax_block<32><<<grid,256,0,stream>>>(out,x,p);
    }
    return {1};
}

static Launch wm_launch_attention_mix(cudaStream_t stream,const wm_op &op,wm_params p) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x, *y=(const float *)op.y;
    // Dense rows include the short Qwen batches that cross the sparse
    // attention threshold. Their masked probabilities are already zero.
    if (!p.verify && p.width%128==0 && p.batch>=16) {
        wm_attention_mix_prefill<<<dim3(p.groups/128,(p.batch+7)/8),32,0,stream>>>(out,x,y,p);
    } else if (p.width%32==0 && (p.position>=64 || (p.verify && p.position+p.batch>64))) {
        // Match single-token reduction on either side of the decode threshold.
        uint start=p.position>=64 ? 0 : 64-p.position;
        if (start) {
            wm_attention_mix<<<dim3(p.groups,start),32,0,stream>>>(out,x,y,(const uint *)op.weight,p,nullptr);
            p.position+=start;
        }
        wm_attention_mix_decode<<<dim3(p.groups/32,p.batch-start),dim3(32,8),0,stream>>>(
            out+start*p.outStep,x+start*p.xStep,y,p);
    } else return {};
    return {1};
}

// ATTENTION_SCORE can consume the entire triplet. ATTENTION_MIX is reached only if the
// scores and normalization were launched separately.
static Launch wm_launch_attention(Device *d,const wm_op *ops,int j,int count,wm_params p,const wm_tree *tree) {
    const wm_op &op=ops[j];
    cudaStream_t stream=d->stream;
    if (!d->attention) return {};
    if (p.bidirectional) {
        // Only the masked DFlash assistant has this shared sliding window.
        if (tree || p.first || p.indexed || !p.window || p.kvBits || p.width!=128 ||
            p.headsPerKV!=4 || p.yStep || p.decode) return {};
        auto out=(float *)op.out;
        auto x=(const float *)op.x, y=(const float *)op.y;
        if (op.kind==ATTENTION_SCORE && p.groups%4==0 && p.stride==p.groups/4*128)
            wm_launch_gqa_score<false>(stream,out,x,y,p,nullptr);
        else if (op.kind==ATTENTION_MIX && p.groups%512==0 && p.stride==p.groups/4) {
            dim3 blocks(p.groups/512,4,p.batch);
            wm_attention_mix_dflash<<<blocks,dim3(32,32),0,stream>>>(out,x,y,p);
        } else return {};
        return {1};
    }
    if (op.kind==ATTENTION_SCORE) {
        if (p.verify && p.position>=64 && !p.indexed && p.width==128 && p.headsPerKV==16 &&
            (p.position+p.batch<=2048 || (p.window && p.window<=2048)) && wm_attention_triplet(ops,j,count,p))
            return wm_launch_attention_muse_window(stream,&op,p,tree);
        if (j+2<count && wm_can_fuse_inkling(d,&op,p)) return {3,wm_launch_attention_flash<128>(d,&op,p)};
        if (wm_can_fuse_attention(d,ops,j,count,p)) {
            if (p.width==128 && d->museCalibrated()) return wm_launch_attention_muse_window(stream,&op,p,nullptr);
            return {3,p.width==128 ? wm_launch_attention_flash<128>(d,&op,p) : wm_launch_attention_flash<256>(d,&op,p)};
        }
    }
    if (tree) {
        wm_launch_attention_gqa<true>(stream,op,p,tree);
        return {1};
    }
    if (p.indexed==WM_SELECTED_KEYS) return wm_launch_attention_mistral(stream,op,p);
    if (p.width==128 && (((p.verify || p.batch==1) && !p.indexed && !p.kvBits && p.headsPerKV==16 && p.position>=64) ||
                        (!p.verify && d->museCalibrated() && p.window && p.headsPerKV%4==0 && p.batch>=16))) {
        wm_launch_attention_gqa<false>(stream,op,p,nullptr);
        return {1};
    }
    if (op.kind==ATTENTION_MIX) return wm_launch_attention_mix(stream,op,p);
    if (p.verify || p.width%32 || p.batch<16) return {};
    uint keys=p.position+p.batch;
    if (p.window && keys>p.window+31) keys=p.window+31;
    wm_attention_score_prefill<<<dim3((keys+63)/64,p.groups,(p.batch+31)/32),128,0,stream>>>(
        (float *)op.out,(const float *)op.x,(const float *)op.y,(const float *)op.weight,p);
    return {1};
}
