#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include "gpu.h"
#include "kernels.metal"
#include "qwen4.metal"
#include "mistral.metal"
#include "inkling.metal"
#include "dflash.metal"
#include "prefill.cuh"
#include "muse_int24.cuh"
#include "attention.cuh"
#include "flash.cuh"
#include "muse_flash.cuh"
#include "selector.cuh"
#include "scan.cuh"
#include "experts.cuh"
#include "tensor.cuh"
#include "index.cuh"
#include "nvfp4.cuh"
#include "route_bf.cuh"
#include "inkling.cuh"
#include "inkling_fp4.cuh"
#include <cstdlib>

struct Device {
    cudaStream_t stream;
    int *tokens;
    int l2;
    bool tensor, fp4, affineHalf, grouped, attention, museInt24;
    uint *packed;
    float *folded;
    size_t capacity;

    // FP4 alone preserves the calibrated Muse path, including verification.
    // With FP16 enabled, limit E2M1 inputs to wide prompt MLPs. Attention,
    // short tails and speculative branches keep higher precision.
    bool museCalibrated() const { return fp4 && !affineHalf; }
    bool museFP4(wm_params p) const { return fp4 && (!affineHalf || (!p.verify && p.batch>=64)); }
};

// The stream serializes projections, so all layers can share one workspace.
static cudaError_t reserve(Device *d, size_t bytes) {
    if (bytes<=d->capacity) return cudaSuccess;
    if (d->packed) cudaFree(d->packed);
    d->packed=nullptr;
    d->capacity=0;
    cudaError_t rc=cudaMalloc(&d->packed,bytes);
    if (rc==cudaSuccess) d->capacity=bytes;
    return rc;
}

// A zero count means the generic kernel must handle this operation.
// Fused launches consume adjacent operations only after validating them.
struct Launch {
    int consumed;
    cudaError_t status;
};

#include "dispatch_attention.cuh"
#include "dispatch_experts.cuh"
#include "dispatch_projection.cuh"

void *wm_open(const char *, char *error) {
    Device *d = new Device{};
    cudaError_t rc = cudaSetDevice(0);
    if (rc == cudaSuccess) rc = cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking);
    if (rc == cudaSuccess) rc = cudaMalloc(&d->tokens, WM_CUDA_MAX_BATCH*sizeof(int));
    if (rc != cudaSuccess) {
        snprintf(error, WM_ERROR_SIZE, "CUDA initialization failed: %s", cudaGetErrorString(rc));
        wm_close(d);
        return nullptr;
    }
    cudaFuncAttributes attr={};
    cudaDeviceGetAttribute(&d->l2,cudaDevAttrL2CacheSize,0);
    const char *setting=std::getenv("WINGMAN_CUDA_TENSOR");
    d->tensor=cudaFuncGetAttributes(&attr,wm_cuda_tensor<1,2>)==cudaSuccess && attr.binaryVersion>=80 && attr.ptxVersion>=80 && (!setting || setting[0]!='0');
    const char *attention=std::getenv("WINGMAN_CUDA_ATTENTION");
    d->attention=!attention || attention[0]!='0';
    const char *grouped=std::getenv("WINGMAN_CUDA_GROUPED");
    d->grouped=d->tensor && (!grouped || grouped[0]!='0');
    const char *fp4=std::getenv("WINGMAN_CUDA_FP4");
    d->fp4=fp4 && fp4[0]=='1';
    const char *fp16=std::getenv("WINGMAN_CUDA_FP16");
    d->affineHalf=fp16 && fp16[0]=='1';
    const char *int24=std::getenv("WINGMAN_CUDA_MUSE_INT24");
    d->museInt24=d->tensor && int24 && int24[0]=='1';
#ifndef WM_SM12_FP4
    if (d->fp4) {
        snprintf(error, WM_ERROR_SIZE, "native FP4 requires a CUDA_ARCH=sm_120a or sm_121a build");
        wm_close(d);
        return nullptr;
    }
#endif
    return d;
}

void wm_close(void *device) {
    Device *d=(Device *)device;
    if (!d) return;
    if (d->tokens) cudaFree(d->tokens);
    if (d->folded) cudaFree(d->folded);
    if (d->packed) cudaFree(d->packed);
    if (d->stream) cudaStreamDestroy(d->stream);
    delete d;
}
void wm_release(void *buffer) { cudaFree(buffer); }

size_t wm_image_budget(void *) {
    size_t available=0,total=0;
    return cudaMemGetInfo(&available,&total)==cudaSuccess ? available*3/4 : 0;
}

int wm_write(void *device, void *buffer, const void *data, size_t bytes) {
    // A pageable host copy on the default stream can finish staging before
    // the device has received the data. Order uploads with the nonblocking
    // inference stream and finish before returning the source buffer to Go.
    cudaStream_t stream = ((Device *)device)->stream;
    cudaError_t rc = cudaMemcpyAsync(buffer, data, bytes, cudaMemcpyHostToDevice, stream);
    return cudaStreamSynchronize(stream) == cudaSuccess && rc == cudaSuccess ? 0 : -1;
}

void *wm_buffer(void *device, const void *data, size_t bytes) {
    char *buf = nullptr;
    if (cudaMalloc(&buf, (bytes + 3) & ~(size_t)3) != cudaSuccess) return nullptr;
    if (data && wm_write(device, buf, data, bytes) != 0) {
        cudaFree(buf);
        return nullptr;
    }
    return buf;
}

int wm_copy(void *device, void *dst, size_t d, void *src, size_t s, size_t bytes) {
    return cudaMemcpyAsync((char *)dst+d,(char *)src+s,bytes,cudaMemcpyDeviceToDevice,((Device *)device)->stream)==cudaSuccess ? 0 : -1;
}

void *wm_contents(void *buffer) { return nullptr; }

void *wm_mapped(void *, void *, size_t) { return nullptr; }

unsigned int wm_fused_prompt_limit(void *device,const wm_op *ops,int count) {
    const Device *d=(const Device *)device;
    uint limit=0;
    for (int j=0;j<count;j++) {
        if (ops[j].kind!=SCORE) continue;
        // Only advertise full prompt batches when every layer bypasses
        // the dense score buffer, including after a sliding window wraps.
        if (j+2>=count || ops[j].params.indexed) return 0;
        wm_params p=wm_batch(ops+j,0,WM_FUSED_MIN);
        uint rows;
        if (canFuseInkling(d,ops+j,p)) rows=WM_FUSED_LIMIT;
        else if (p.width==128 && p.headsPerKV==16 && canFuseAttention(d,ops,j,count,p)) rows=musePromptLimit;
        else return 0;
        limit=limit ? std::min(limit,rows) : rows;
    }
    return limit;
}

unsigned int wm_prompt_pitch(void *device,const wm_op *ops,int count) {
    return ((Device *)device)->attention ? wm_qwen_pitch(ops,count,1) : 0;
}

// Pick a backend path by operation first. Each helper owns its eligibility
// checks and reports exactly how many operations it consumed.
static Launch wm_launch(Device *d,const wm_op *ops,int j,int count,wm_params p,int n,const wm_tree *tree) {
    const wm_op &op=ops[j];
    cudaStream_t stream=d->stream;
    float *out=(float *)op.out;
    const float *x=(const float *)op.x, *y=(const float *)op.y;
    const float *weight=(const float *)op.weight;
    switch (op.kind) {
    case PROJECT:
        return wm_launch_projection(d,&op,count-j,p,n);
    case IMAGE_ATTENTION:
        return wm_encoder_attention(d,op,p);
    case GATE:
        return wm_muse_gate(d,&op,count-j,p);
    case Q_EXPERT_IN:
    case Q_EXPERT_OUT:
        return wm_launch_experts(d,&op,count-j,p);
    case Q_INDEX_SCORE:
        if (!d->attention) return {};
        return wm_launch_index<true>(d,&op,count-j,p);
    case Q_SELECT_BLOCKS:
        if (!d->attention || tree) return {};
        return wm_qwen_blocks(d,&op,count-j,p);
    case M_INDEX:
        if (!d->attention) return {};
        return wm_launch_index<false>(d,&op,count-j,p);
    case M_SELECT:
        if (!d->attention || p.position+p.batch<1024) return {};
        if (p.position+p.batch>p.stride)
            wm_cuda_select<false><<<p.batch,256,0,stream>>>(out,x,p);
        break;
    case SCORE:
    case MIX:
        return wm_launch_attention(d,ops,j,count,p,tree);
    case SOFTMAX:
        if (!d->attention) return {};
        return wm_launch_softmax(stream,ops,j,p,tree);
    case Q_ROPE4:
        if (!tree) return {};
        wm_tree_rope<<<dim3(p.groups,p.batch),32,0,stream>>>(out,x,y,p,tree);
        break;
    case M_READ:
    case M_WRITE: {
        if (p.verify || p.batch<32) return {};
        int steps=wm_mistral_residual(&op,count-j);
        if (!steps) return {};
        const wm_op &read=ops[j+steps-2], &norm=ops[j+steps-1];
        auto kernel=steps==3 ? wm_mistral_residual_norm<true> : wm_mistral_residual_norm<false>;
        kernel<<<p.batch,256,0,stream>>>((float *)read.x,x,y,weight,(const float *)read.y,
            (float *)norm.out,(const float *)norm.y,norm.params.eps);
        return {steps};
    }
    case Q_INJECT: {
        if (p.width!=2048 || !wm_inject_norm(&op,count-j)) return {};
        const wm_op &norm=ops[j+1];
        p.eps=norm.params.eps;
        if (p.batch>=512 && !p.verify && wm_next_gate(&op,count-j)) {
            const wm_op &gate=ops[j+2];
            wm_cuda_inject_rms<true><<<p.batch,dim3(32,4),0,stream>>>(out,x,y,(float *)norm.out,
                (const float *)norm.y,p,(const uint *)gate.weight,(float *)gate.out);
            return {3};
        }
        if (p.batch<16)
            wm_cuda_inject_decode<<<dim3(p.batch,4),256,0,stream>>>(out,x,y,(float *)norm.out,(const float *)norm.y,p);
        else
            wm_cuda_inject_rms<false><<<p.batch,dim3(32,4),0,stream>>>(out,x,y,(float *)norm.out,(const float *)norm.y,p);
        return {2};
    }
    case Q_RMS:
        if (p.groups!=1) return {};
        if (p.width==2304 && p.headsPerKV==2) wm_ink_norm<Q_RMS><<<p.batch,256,0,stream>>>(out,x,y,p);
        else if (p.width==6656) wm_cuda_rms<6656><<<p.batch,256,0,stream>>>(out,x,y,p);
        else if (p.width==3072) wm_cuda_rms<3072><<<p.batch,256,0,stream>>>(out,x,y,p);
        else return {};
        break;
    case Q_CONV: {
        uint tiles=wm_conv_tiles(&op,p);
        if (!tiles) return {};
        dim3 grid((p.width+127)/128,tiles);
        if (p.stride==1) wm_cuda_conv<1><<<grid,128,0,stream>>>(out,x,y,p);
        else wm_cuda_conv<3><<<grid,128,0,stream>>>(out,x,y,p);
        break;
    }
    case Q_DELTA:
        if (p.width!=128 || p.batch<8) return {};
        wm_cuda_scan<1,2><<<dim3(16,p.groups/128),dim3(32,4),0,stream>>>(out,x,y,weight,p);
        break;
    case M_GDP:
        if (p.width!=128 || p.stride!=64 || p.headsPerKV!=3 || p.batch<8) return {};
        wm_cuda_scan<3,1><<<dim3(16,p.groups/64),dim3(32,4),0,stream>>>(out,x,y,weight,p);
        break;
    case IK_PUSH:
        if (p.width!=2304) return {};
        wm_ink_norm<IK_PUSH><<<p.batch,256,0,stream>>>(out,x,y,p);
        break;
    case IK_JOIN:
        if (p.width!=2304) return {};
        wm_ink_norm<IK_JOIN><<<dim3(p.batch,2),256,0,stream>>>(out,x,y,p);
        break;
    case IK_DEPTH:
        if (p.width!=2304) return {};
        switch (p.stride) {
        case 2: wm_ink_depth<2><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 3: wm_ink_depth<3><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 4: wm_ink_depth<4><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 5: wm_ink_depth<5><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        default: return {};
        }
        break;
    case IK_CONV:
        if (p.verify || p.batch<8) return {};
        wm_ink_conv<<<dim3((p.width+127)/128,p.batch-2),128,0,stream>>>(out,x,y,weight,p);
        break;
    case IK_SOFTMAX:
        if (p.width!=16 || p.stride<128) return {};
        wm_ink_softmax<<<dim3(p.groups,p.batch),256,0,stream>>>(out,x,y,weight,p);
        break;
    default: return {};
    }
    return {1};
}


static int wm_dispatch(void *device, const wm_tree *tree, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *error) {
    if (n<1 || (ids && n>WM_CUDA_MAX_BATCH)) {
        snprintf(error, WM_ERROR_SIZE, "CUDA batch of %d tokens is outside 1..%d", n, WM_CUDA_MAX_BATCH);
        return -1;
    }
    cudaStream_t stream = ((Device *)device)->stream;
    cudaError_t rc = cudaSetDevice(0);
    int *tokens=((Device *)device)->tokens;
    if (rc==cudaSuccess && ids && n>1) rc=cudaMemcpyAsync(tokens,ids,n*sizeof(int),cudaMemcpyHostToDevice,stream);
    // Layer-major execution. Stateful scans consume all token rows in order.
    for (int j=0; j<count && rc==cudaSuccess; j++) {
        const wm_op &op=ops[j];
        if (op.output && !logits) break;
        if (uint(pos+n)<=op.minPosition) continue;
        wm_params p=wm_batch(&op,pos,n);
        p.token=ids ? ids[0] : 0;
        Launch launch=wm_launch((Device *)device,ops,j,count,p,n,tree);
        if (launch.status!=cudaSuccess) {
            rc=launch.status;
            break;
        }
        if (launch.consumed) {
            j+=launch.consumed-1;
        } else {
            dim3 grid(wm_groups(&op,p),wm_rows(&op,p));
            dim3 threads(32);
            if (op.kind==Q_INJECT || op.kind==M_READ || op.kind==M_WRITE || op.kind==M_QKV)
                threads.x=256;
#define LAUNCH(kind, name) case kind: name<<<grid,threads,0,stream>>>((float *)op.out, \
    (const float *)op.x, (const float *)op.y, (const uint *)op.weight, p, \
    (kind==Q_EMBED4 || kind==DFLASH_TOP) && n>1 ? tokens : nullptr); break
            switch (op.kind) {
                LAUNCH(PROJECT, wm_project);
                LAUNCH(IMAGE_ATTENTION, wm_image_attention);
                LAUNCH(IMAGE_PATCH, wm_image_patch);
                LAUNCH(IMAGE_NORM, wm_image_norm);
                LAUNCH(IMAGE_GELU, wm_image_gelu);
                LAUNCH(IMAGE_MODULATE, wm_image_modulate);
                LAUNCH(IMAGE_QK, wm_image_qk);
                LAUNCH(IMAGE_PACK, wm_image_pack);
                LAUNCH(CAUSAL_ATTENTION, wm_causal_attention);
                LAUNCH(GEGLU, wm_geglu);
                LAUNCH(SCORE, wm_score);
                LAUNCH(SOFTMAX, wm_softmax);
                LAUNCH(MIX, wm_mix);
                LAUNCH(ADD, wm_add);
                LAUNCH(GATE, wm_gate);
                LAUNCH(Q_EMBED4, wm_embed4);
                LAUNCH(Q_RMS, wm_rms);
                LAUNCH(Q_SILU, wm_silu);
                LAUNCH(Q_MIX_STREAMS, wm_mix_streams);
                LAUNCH(Q_INJECT, wm_inject);
                LAUNCH(Q_PLE, wm_ple);
                LAUNCH(Q_CONV, wm_conv);
                LAUNCH(Q_DECAY, wm_decay);
                LAUNCH(Q_L2, wm_l2);
                LAUNCH(Q_DELTA, wm_delta);
                LAUNCH(Q_GATED_RMS, wm_gated_rms);
                LAUNCH(Q_ROPE4, wm_rope4);
                LAUNCH(Q_GATE4, wm_gate4);
                LAUNCH(Q_ROUTE, wm_route);
                LAUNCH(Q_EXPERT_IN, wm_expert_in);
                LAUNCH(Q_EXPERT_OUT, wm_expert_out);
                LAUNCH(Q_SHARED, wm_shared);
                LAUNCH(Q_POOL, wm_pool);
                LAUNCH(Q_INDEX_SCORE, wm_index_score);
                LAUNCH(Q_SELECT_BLOCKS, wm_select_blocks);
                LAUNCH(M_READ, wm_m_read);
                LAUNCH(M_WRITE, wm_m_write);
                LAUNCH(M_QKV, wm_m_qkv);
                LAUNCH(M_GDP, wm_m_gdp);
                LAUNCH(M_NORM, wm_m_norm);
                LAUNCH(M_INDEX, wm_m_index);
                LAUNCH(M_SELECT, wm_m_select);
                LAUNCH(IK_PUSH, wm_ik_push);
                LAUNCH(IK_DEPTH, wm_ik_depth);
                LAUNCH(IK_JOIN, wm_ik_join);
                LAUNCH(IK_CONTROL, wm_ik_control);
                LAUNCH(IK_CONV, wm_ik_conv);
                LAUNCH(IK_CLIP, wm_ik_clip);
                LAUNCH(IK_SOFTMAX, wm_ik_softmax);
                LAUNCH(DS_MIX, wm_ds_mix);
                LAUNCH(DS_MASK, wm_ds_mask);
                LAUNCH(DS_CONTEXT, wm_ds_context);
                LAUNCH(DS_INPUT, wm_ds_input);
                LAUNCH(DS_GATE, wm_ds_gate);
                LAUNCH(DS_ADD, wm_ds_add);
                LAUNCH(DS_PICK, wm_ds_pick);
                LAUNCH(M_SQRELU, wm_m_sqrelu);
                LAUNCH(M_ROUTE, wm_m_route);
                LAUNCH(PACK_KV, wm_pack_kv);
                LAUNCH(DFLASH_CONV, wm_dflash_conv);
                LAUNCH(DFLASH_TOP, wm_dflash_top);
                LAUNCH(DFLASH_CODES, wm_dflash_codes);
                LAUNCH(DFLASH_EDGES, wm_dflash_edges);
                LAUNCH(TAP, wm_tap);
                LAUNCH(HISTORY, wm_history);
                default: break;
            }
#undef LAUNCH
        }
        rc=cudaGetLastError();
    }
    if (logits && rc==cudaSuccess)
        rc = cudaMemcpyAsync(logits, ops[count-1].out, bytes, cudaMemcpyDeviceToHost, stream);
    cudaError_t sync = cudaStreamSynchronize(stream);
    if (rc==cudaSuccess) rc = sync;
    if (rc==cudaSuccess) return 0;
    snprintf(error, WM_ERROR_SIZE, "CUDA execution failed: %s", cudaGetErrorString(rc));
    return -1;
}

int wm_run(void *device,const wm_op *ops,int count,const int *ids,int n,int pos,
           float *logits,size_t bytes,char *error) {
    return wm_dispatch(device,nullptr,ops,count,ids,n,pos,logits,bytes,error);
}

extern "C" int wm_verify_tree(void *device,const wm_op *ops,int count,const int *ids,int n,int pos,
                                   const unsigned char *parent,float *logits,size_t bytes,char *error) {
    Device *d=(Device *)device;
    wm_tree tree={};
    if (!d->attention || pos<64 || count<1 || !ops[0].params.verify || !wm_build_tree(&tree,parent,n)) {
        snprintf(error,WM_ERROR_SIZE,"invalid CUDA tree verification request");
        return -1;
    }
    // The first 16 entries hold the batch's token IDs.
    static_assert(sizeof(tree)<=(WM_CUDA_MAX_BATCH-WM_TREE_ROWS)*sizeof(int));
    auto *paths=reinterpret_cast<wm_tree *>(d->tokens+WM_TREE_ROWS);
    cudaError_t rc=cudaMemcpyAsync(paths,&tree,sizeof(tree),cudaMemcpyHostToDevice,d->stream);
    if (rc!=cudaSuccess) {
        snprintf(error,WM_ERROR_SIZE,"CUDA tree upload: %s",cudaGetErrorString(rc));
        return -1;
    }
    return wm_dispatch(device,paths,ops,count,ids,n,pos,logits,bytes,error);
}

extern "C" int wm_keep_path(void *device,const wm_op *ops,int count,int pos,
                                 const unsigned char *path,int n) {
    if (!wm_valid_path(path,n)) return -1;
    wm_kept_rows rows={};
    rows.count=n;
    for (int i=1;i<n;i++) rows.row[i]=path[i];
    cudaStream_t stream=((Device *)device)->stream;
    for (int j=0;j<count;j++) {
        const wm_op &op=ops[j];
        wm_params p=op.params;
        p.stride=wm_kv_stride(&op);
        if (!p.stride) continue;
        p.position=pos;
        wm_tree_keep<<<(p.stride+255)/256,256,0,stream>>>((uint *)op.out,p,rows);
    }
    cudaError_t rc=cudaGetLastError();
    return cudaStreamSynchronize(stream)==cudaSuccess && rc==cudaSuccess ? 0 : -1;
}
