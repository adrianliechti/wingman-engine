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

// Inkling shares one KV head across three query heads. Its relative
// bias and sink require a separate causal attention specialization.
static bool canFuseInkling(const Device *d,const wm_op *score,wm_params p) {
    const wm_op &norm=score[1], &mix=score[2];
    return CUDART_VERSION>=12000 && d->tensor && d->attention && d->affineHalf &&
        !p.verify && !p.bidirectional && !p.indexed && !p.kvBits && p.batch>=WM_FUSED_MIN &&
        p.position+p.batch<=WM_FUSED_LIMIT && p.width==128 && p.headsPerKV==3 &&
        p.groups%3==0 && p.stride==p.groups/3*128 && p.xStep==p.groups*128 &&
        norm.kind==IK_SOFTMAX && norm.params.width==16 && norm.params.xStep==p.groups*16 &&
        norm.params.yStep==p.groups && norm.groups==p.groups && norm.out==score->out &&
        norm.params.slots==p.slots && norm.params.window==p.window &&
        mix.kind==MIX && mix.x==norm.out && mix.params.width==p.width &&
        mix.groups==p.groups*128 && mix.params.stride==p.stride &&
        mix.params.slots==p.slots && mix.params.window==p.window &&
        mix.params.headsPerKV==p.headsPerKV && !mix.params.kvBits &&
        mix.out!=score->x && mix.out!=norm.x && mix.out!=norm.y;
}

// Only fuse a causal SCORE -> SOFTMAX -> MIX with matching KV layouts.
static bool attentionTriplet(const wm_op *ops,int j,int count,wm_params p) {
    if (p.bidirectional || p.kvBits || j+2>=count ||
        !p.headsPerKV || p.headsPerKV%8 || p.groups%p.headsPerKV ||
        p.stride!=p.groups/p.headsPerKV*p.width || p.xStep%4) return false;
    const wm_op &score=ops[j], &norm=ops[j+1], &mix=ops[j+2];
    return !score.output && norm.kind==SOFTMAX && mix.kind==MIX && score.x!=mix.out &&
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
static bool canFuseAttention(const Device *d,const wm_op *ops,int j,int count,wm_params p) {
    if (CUDART_VERSION<12000 || !d->tensor || !d->attention || p.verify || p.batch<WM_FUSED_MIN ||
        !attentionTriplet(ops,j,count,p)) return false;
    if (p.width==128 && !p.indexed && p.headsPerKV==16) {
        if (p.position+p.batch>musePromptLimit) return false;
        // Match the separate FP32 reductions in calibrated Muse. The
        // first 64 positions use the ordinary short decode reduction.
        return !d->fp4 || (p.window && p.window<=2048 && p.position>=64);
    }
    if (p.position+p.batch>WM_FUSED_LIMIT || p.width!=256 || !d->affineHalf || !p.format) return false;
    if (p.indexed==WM_BLOCK_MASK) return j>0 && wm_qwen_triplet(ops+j,0);
    return !p.indexed || (p.indexed==WM_SELECTED_KEYS && p.window && p.wStep>=p.window);
}

template<uint D>
static cudaError_t flash(Device *d,const wm_op *score,wm_params p) {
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
        wm_muse_prefill(stream,out,q,(const float *)score->y,(const float *)mix.y,data,p,first,keys,step);
        return cudaGetLastError();
    }
    dim3 pack((keys*(D/4)+255)/256,heads);
    wm_flash_pack<D><<<pack,256,0,stream>>>(data,(const float *)score->y,(const float *)mix.y,p,first,keys);
    dim3 blocks((p.batch+3)/4,p.groups/8), threads(32,4);
    if (D==128 && score[1].kind==IK_SOFTMAX) {
        const wm_op &norm=score[1];
        wm_relative rel={(const float *)norm.x,(const float *)norm.y,(const float *)norm.weight,norm.params.stride};
        wm_flash<128,0,true><<<dim3((p.batch+31)/32,p.groups),threads,0,stream>>>(out,q,data,nullptr,p,first,keys,step,rel);
    } else if (D==256 && p.indexed==WM_BLOCK_MASK && p.position+p.batch>WM_QWEN_BUDGET) {
        float *list=(float *)score[-1].x;
        uint stride=score[-1].params.xStep;
        wm_cuda_rank<<<p.batch,32,0,stream>>>((float *)score->weight,p.wStep,list,stride,p);
        p.wStep=stride;
        wm_flash<D,WM_BLOCK_MASK><<<blocks,threads,0,stream>>>(out,q,data,list,p,first,keys,step);
    } else if (D==256 && p.indexed==WM_SELECTED_KEYS) {
        wm_flash<D,WM_SELECTED_KEYS><<<blocks,threads,0,stream>>>(
            out,q,data,(const float *)score->weight,p,first,keys,step);
    } else {
        wm_flash<D,0><<<blocks,threads,0,stream>>>(out,q,data,nullptr,p,first,keys,step);
    }
    return cudaGetLastError();
}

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

void *wm_buffer(void *device, const void *data, size_t bytes) {
    cudaStream_t stream = ((Device *)device)->stream;
    char *buf = nullptr;
    if (cudaMalloc(&buf, (bytes + 3) & ~(size_t)3) != cudaSuccess) return nullptr;
    if (!data) return buf;

    // Copies must complete before returning to Go, which owns the host data.
    cudaError_t rc = cudaMemcpyAsync(buf, data, bytes, cudaMemcpyHostToDevice, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess || rc != cudaSuccess) {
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

int wm_write(void *buffer, const float *data, size_t bytes) {
    return cudaMemcpy(buffer, data, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

// The tree uses the same reduction order as ordinary decoding. Its only
// difference is the physical KV row to visit for each ancestor.
template<bool Tree>
static void wm_grouped_attention(cudaStream_t stream,const wm_op &op,wm_params p,const wm_tree *tree) {
    float *out=(float *)op.out;
    const float *x=(const float *)op.x, *y=(const float *)op.y;
    bool linear=!p.window && !p.slots && !p.kvBits && p.position+p.batch>2048;
    if (op.kind==SCORE) {
        uint keys=p.position+p.batch;
        if (p.window && keys>p.window) keys=p.window;
        uint tile=linear ? 256 : 512;
        dim3 blocks((keys+tile-1)/tile,p.groups/4,p.batch);
        if (linear) wm_cuda_gqa_scores<Tree,true><<<blocks,dim3(32,4),0,stream>>>(out,x,y,p,tree);
        else wm_cuda_gqa_scores<Tree><<<blocks,dim3(32,4),0,stream>>>(out,x,y,p,tree);
        return;
    }
    if (linear) {
        wm_cuda_gqa_values<Tree,true><<<dim3(p.groups/512,p.batch),dim3(32,8),0,stream>>>(out,x,y,p,tree);
        return;
    }
    // Keep the original short-prefix reduction for FP4 prefill.
    uint start=p.position>=64 ? 0 : ((64-p.position+31)/32)*32;
    if (start>p.batch) start=p.batch;
    if (start) wm_mix<<<dim3(p.groups,start),32,0,stream>>>(out,x,y,(const uint *)op.weight,p,nullptr);
    if (start<p.batch) {
        p.position+=start;
        dim3 blocks(p.groups/512,p.batch-start);
        wm_cuda_gqa_values<Tree><<<blocks,dim3(32,8),0,stream>>>(out+start*p.outStep,x+start*p.xStep,y,p,tree);
    }
}

// The block list and softmax ranks are independent of KV storage.
// Specialize the two cache reads so the FP32 path keeps vector loads.
template<uint Bits>
static void wm_qwen_compact(cudaStream_t stream,const wm_op *ops,wm_params p) {
    const wm_op &op=*ops;
    const wm_op &norm=ops[1], &mix=ops[2];
    wm_params softmax=wm_batch(&norm,p.position,p.batch), values=wm_batch(&mix,p.position,p.batch);
    p.outStep=p.groups*WM_QWEN_COMPACT;
    softmax.outStep=softmax.xStep=values.xStep=p.outStep;
    float *list=(float *)ops[-1].x;
    uint pitch=ops[-1].params.xStep;
    wm_cuda_rank<<<p.batch,32,0,stream>>>((float *)op.weight,p.wStep,list,pitch,p);
    wm_cuda_selected_scores<false,Bits><<<dim3(WM_QWEN_BUDGET/64+1,p.groups/8,p.batch),dim3(32,2),0,stream>>>(
        (float *)op.out,(const float *)op.x,(const float *)op.y,list,pitch,p);
    wm_cuda_softmax<9,true><<<dim3(p.groups,p.batch),256,0,stream>>>((float *)norm.out,(const float *)norm.x,
        softmax,(const float *)op.weight,p.wStep);
    wm_cuda_indexed_values<true,false,Bits><<<dim3(p.groups/8,p.batch),dim3(32,4),0,stream>>>(
        (float *)mix.out,(const float *)mix.x,(const float *)mix.y,list,pitch,values);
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
        wm_params p=wm_batch(&op,pos,n);
        p.token=ids ? ids[0] : 0;
        dim3 grid(wm_groups(&op,pos+n-1),wm_rows(&op,p));
        Device *d=(Device *)device;
        if (op.kind==SCORE && p.verify && d->attention && p.position>=64 && !p.indexed &&
            p.width==128 && p.headsPerKV==16 && (p.position+p.batch<=2048 || (p.window && p.window<=2048)) &&
            attentionTriplet(ops,j,count,p)) {
            // Short histories fit in shared memory. Use the same FP32
            // reduction order for the tree, a chain and a single path.
            const wm_op &mix=ops[j+2];
            dim3 grid(p.groups/4,p.batch), threads(32,8);
            if (tree) wm_cuda_window<true><<<grid,threads,0,stream>>>(
                (float *)mix.out,(const float *)op.x,(const float *)op.y,(const float *)mix.y,p,mix.params.outStep,tree);
            else wm_cuda_window<<<grid,threads,0,stream>>>(
                (float *)mix.out,(const float *)op.x,(const float *)op.y,(const float *)mix.y,p,mix.params.outStep);
            j+=2;
        } else if (tree && op.kind==Q_ROPE4) {
            wm_tree_rope<<<grid,32,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p,tree);
        } else if (tree && (op.kind==SCORE || op.kind==MIX)) {
            wm_grouped_attention<true>(stream,op,p,tree);
        } else if (op.kind==SOFTMAX && d->attention && p.verify && !p.window &&
                   p.position+p.batch>2048 && p.width==128 && j && ops[j-1].kind==SCORE &&
                   ops[j-1].params.headsPerKV==16 && !ops[j-1].params.indexed) {
            uint threads=p.position+p.batch>8192 ? 1024 : 512;
            wm_cuda_long_softmax<<<grid,threads,0,stream>>>((float *)op.out,(const float *)op.x,p,tree);
        } else if (tree && op.kind==SOFTMAX) {
            wm_tree_softmax<<<grid,32,0,stream>>>((float *)op.out,(const float *)op.x,p,tree);
        } else if (op.kind==Q_INJECT && p.width==2048 && p.groups==4 && p.stride==4 &&
            j+1<count && ops[j+1].kind==Q_RMS && !ops[j+1].output && ops[j+1].x==op.out &&
            ops[j+1].groups==4 && ops[j+1].params.width==2048 && !ops[j+1].params.headsPerKV &&
            ops[j+1].params.outStep==p.outStep) {
            const wm_op &norm=ops[++j];
            p.eps=norm.params.eps;
            wm_cuda_inject_rms<<<p.batch,dim3(32,4),0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(float *)norm.out,(const float *)norm.y,p);
        } else if (op.kind==PROJECT && p.iteration && n>2 && n<=8 && d->tensor &&
                   j+2<count && wm_ds_can_fold(&op)) {
            rc=dsProject(d,&op,n-1);
            if (rc!=cudaSuccess) break;
            j+=2;
        } else if (op.kind==PROJECT && p.format==1 && p.batch<=8 && !(p.xStep%4) && !(p.width%4) &&
                   (p.width==2304 || p.groups==2304 || (p.width==4608 && p.groups==64))) {
            wm_ink_run_mv(stream,op,p);
        } else if (op.kind==Q_RMS && p.groups==1 && p.width==2304 && p.headsPerKV==2) {
            wm_ink_norm<Q_RMS><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (op.kind==IK_PUSH && p.width==2304) {
            wm_ink_norm<IK_PUSH><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (op.kind==IK_JOIN && p.width==2304) {
            wm_ink_norm<IK_JOIN><<<dim3(p.batch,2),256,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (op.kind==IK_DEPTH && p.width==2304 && p.stride>=2 && p.stride<=5) {
            float *out=(float *)op.out;
            const float *bank=(const float *)op.x,*query=(const float *)op.y;
            switch (p.stride) {
            case 2: wm_ink_depth<2><<<p.batch,256,0,stream>>>(out,bank,query,p); break;
            case 3: wm_ink_depth<3><<<p.batch,256,0,stream>>>(out,bank,query,p); break;
            case 4: wm_ink_depth<4><<<p.batch,256,0,stream>>>(out,bank,query,p); break;
            case 5: wm_ink_depth<5><<<p.batch,256,0,stream>>>(out,bank,query,p); break;
            }
        } else if (op.kind==IK_CONV && !p.verify && p.batch>=8) {
            wm_ink_conv<<<dim3((p.width+127)/128,p.batch-2),128,0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)op.weight,p);
        } else if (op.kind==IK_SOFTMAX && p.width==16 && p.stride>=128) {
            wm_ink_softmax<<<grid,256,0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)op.weight,p);
        } else if (op.kind==Q_RMS && p.groups==1 && (p.width==6656 || p.width==3072)) {
            if (p.width==6656)
                wm_cuda_rms<6656><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
            else
                wm_cuda_rms<3072><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (op.kind==Q_CONV && p.stride==1 && p.batch>=8) {
            dim3 blocks((p.width+127)/128,(p.batch+7)/8);
            wm_cuda_conv<8><<<blocks,128,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (op.kind==Q_DELTA && p.width==128 && p.batch>=8) {
            dim3 blocks(32,p.groups/128);
            wm_cuda_scan<1,2><<<blocks,dim3(32,2),0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)op.weight,p);
        } else if (op.kind==M_GDP && p.width==128 && p.stride==64 && p.headsPerKV==3 && p.batch>=8) {
            dim3 blocks(16,p.groups/64);
            wm_cuda_scan<3,1><<<blocks,dim3(32,4),0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)op.weight,p);
        } else if (d->attention && op.kind==Q_INDEX_SCORE && p.width==128 && p.headsPerKV==4 && p.batch>=4) {
            if ((p.position+p.batch)/4>p.stride) {
                dim3 blocks(((p.position+p.batch)/4+7)/8,(p.batch+3)/4);
                wm_cuda_index<true><<<blocks,dim3(32,8),0,stream>>>((float *)op.out,(const float *)op.x,
                    (const float *)op.y,nullptr,p);
            }
        } else if (d->attention && op.kind==Q_SELECT_BLOCKS && (p.position+p.batch)/4>p.stride) {
            wm_cuda_select<true><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,p);
        } else if (d->attention && op.kind==M_INDEX && p.width==128 && p.headsPerKV==4 && p.batch>=4) {
            if (p.position+p.batch>p.stride) {
                dim3 blocks((p.position+p.batch+7)/8,(p.batch+3)/4);
                wm_cuda_index<false><<<blocks,dim3(32,8),0,stream>>>((float *)op.out,(const float *)op.x,
                    (const float *)op.y,(const float *)op.weight,p);
            }
        } else if (d->attention && op.kind==M_SELECT && p.position+p.batch>=1024) {
            if (p.position+p.batch>p.stride)
                wm_cuda_select<false><<<p.batch,256,0,stream>>>((float *)op.out,(const float *)op.x,p);
        } else if (op.kind==SCORE && j+2<count && canFuseInkling(d,&op,p)) {
            rc=flash<128>(d,&op,p);
            if (rc!=cudaSuccess) break;
            j+=2;
        } else if (op.kind==SCORE && canFuseAttention(d,ops,j,count,p)) {
            if (p.width==128 && d->fp4) {
                const wm_op &mix=ops[j+2];
                wm_cuda_window<<<dim3(p.groups/4,p.batch),dim3(32,8),0,stream>>>(
                    (float *)mix.out,(const float *)op.x,(const float *)op.y,
                    (const float *)mix.y,p,mix.params.outStep);
            } else {
                rc=p.width==128 ? flash<128>(d,&op,p) : flash<256>(d,&op,p);
                if (rc!=cudaSuccess) break;
            }
            j+=2;
        } else if (d->attention && p.indexed==WM_SELECTED_KEYS && !p.verify && !p.kvBits &&
                   p.batch>=16 && p.width==256 && p.headsPerKV==16 && p.stride==256) {
            const float *list=(const float *)op.weight;
            if (op.kind==SCORE) {
                wm_cuda_selected_scores<true><<<dim3((p.window+63)/64,p.groups/8,p.batch),dim3(32,2),0,stream>>>(
                    (float *)op.out,(const float *)op.x,(const float *)op.y,list,p.wStep,p);
            } else {
                wm_cuda_indexed_values<true,true><<<dim3(p.groups/2048,p.batch),dim3(32,4),0,stream>>>(
                    (float *)op.out,(const float *)op.x,(const float *)op.y,list,p.wStep,p);
            }
        } else if (d->attention && op.kind==MIX && p.indexed==WM_SELECTED_KEYS && p.position>=64 && p.width%32==0) {
            wm_cuda_decode_values<true><<<dim3(p.groups/32,p.batch),dim3(32,8),0,stream>>>(
                (float *)op.out,(const float *)op.x,(const float *)op.y,p,(const float *)op.weight);
        } else if (d->attention && op.kind==SCORE && !p.verify && p.batch>=16 &&
                   p.position>=WM_QWEN_BUDGET && j>0 && j+2<count && wm_qwen_triplet(&op,1)) {
            if (p.kvBits==8) wm_qwen_compact<8>(stream,&op,p);
            else if (p.kvBits==4) wm_qwen_compact<4>(stream,&op,p);
            else wm_qwen_compact<0>(stream,&op,p);
            j+=2;
        } else if (d->attention && !p.verify && !p.bidirectional && op.kind==SOFTMAX && p.batch>=8 && p.position+p.batch>768 &&
                   (p.position+p.batch<=8192 || (p.window && p.window<=8192))) {
            uint keys=p.position+p.batch;
            if (p.window && keys>p.window) keys=p.window;
            if (keys<=2048)
                wm_cuda_softmax<8><<<grid,256,0,stream>>>((float *)op.out,(const float *)op.x,p);
            else if (keys<=4096)
                wm_cuda_softmax<16><<<grid,256,0,stream>>>((float *)op.out,(const float *)op.x,p);
            else
                wm_cuda_softmax<32><<<grid,256,0,stream>>>((float *)op.out,(const float *)op.x,p);
        } else if (d->attention && !p.bidirectional && p.width==128 && (op.kind==SCORE || op.kind==MIX) &&
                   (((p.verify || p.batch==1) && !p.indexed && !p.kvBits && p.headsPerKV==16 && p.position>=64) ||
                    (!p.verify && d->fp4 && p.window && p.headsPerKV%4==0 && p.batch>=16))) {
            wm_grouped_attention<false>(stream,op,p,nullptr);
        } else if (d->attention && !p.verify && !p.bidirectional && op.kind==SCORE && p.indexed!=WM_SELECTED_KEYS && p.width%32==0 && p.batch>=16) {
            uint keys=p.position+p.batch;
            if (p.window && keys>p.window+31) keys=p.window+31;
            dim3 blocks((keys+63)/64,p.groups,(p.batch+31)/32);
            wm_cuda_scores<<<blocks,128,0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)op.weight,p);
        } else if (d->attention && !p.verify && !p.bidirectional && op.kind==MIX && p.batch>=16 && p.width==256 && p.headsPerKV%4==0 &&
                   p.groups%2048==0 && !p.window && !p.kvBits && j>=2 && ops[j-2].kind==SCORE &&
                   ops[j-2].params.indexed==WM_BLOCK_MASK && ops[j-1].kind==SOFTMAX) {
            const wm_op &score=ops[j-2];
            dim3 blocks(p.groups/2048,p.batch);
            wm_cuda_indexed_values<<<blocks,dim3(32,4),0,stream>>>((float *)op.out,(const float *)op.x,
                (const float *)op.y,(const float *)score.weight,score.params.wStep,p);
        } else if (d->attention && !p.verify && !p.bidirectional && op.kind==MIX && p.indexed!=WM_SELECTED_KEYS && p.width%128==0 && p.batch>=16) {
            dim3 blocks(p.groups/128,(p.batch+7)/8);
            wm_cuda_values<<<blocks,32,0,stream>>>((float *)op.out,(const float *)op.x,(const float *)op.y,p);
        } else if (d->attention && !p.bidirectional && op.kind==MIX && p.indexed!=WM_SELECTED_KEYS && p.width%32==0 &&
                   (p.position>=64 || (p.verify && p.position+p.batch>64))) {
            // Match the single-token reduction on either side of the
            // decode kernel threshold, even inside a verification.
            uint start=p.position>=64 ? 0 : 64-p.position;
            if (start) {
                wm_mix<<<dim3(p.groups,start),32,0,stream>>>((float *)op.out,(const float *)op.x,
                    (const float *)op.y,(const uint *)op.weight,p,nullptr);
                p.position+=start;
            }
            dim3 blocks(p.groups/32,p.batch-start);
            wm_cuda_decode_values<<<blocks,dim3(32,8),0,stream>>>((float *)op.out+start*p.outStep,
                (const float *)op.x+start*p.xStep,(const float *)op.y,p);
        } else
#ifdef WM_SM12_FP4
        // On GB10 packing becomes faster at 512 rows. Use the direct
        // expert path for shorter prompts, verification and decode.
        if (d->fp4 && p.batch>=512 && op.kind==Q_EXPERT_IN &&
            (p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8) &&
            p.stride%64==0 && p.width%64==0 && j+1<count && ops[j+1].kind==Q_EXPERT_OUT &&
            ops[j+1].params.format==p.format) {
            const wm_op &down=ops[++j];
            wm_params q=wm_batch(&down,pos,n);
            uint experts=p.elements/(2*p.stride*p.width);
            uint slots=p.batch*q.headsPerKV;
            uint nt=experts+slots/16;
            // One workspace for either activation, plus down outputs.
            size_t packing=std::max(size_t(p.batch)*p.width,size_t(slots)*p.stride)/2;
            size_t output=size_t(slots)*q.stride;
            rc=reserve(d,sizeof(uint)*(packing+output+1)+sizeof(wm_tile)*nt);
            if (rc!=cudaSuccess) break;
            float *parts=(float *)(d->packed+packing);
            uint *used=d->packed+packing+output;
            wm_tile *tiles=(wm_tile *)(used+1);
            bool nv=p.format==WM_EXPERT_NVFP4;
            if (d->grouped) {
                rc=cudaMemsetAsync(used,0,sizeof(uint),stream);
                if (rc!=cudaSuccess) break;
                wm_route_tiles<<<experts,32,0,stream>>>(used,tiles,(const float *)op.y,slots);
                if (nv) wm_ink_low<true,true>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
                else wm_ink_low<false,true>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
            } else {
                if (nv) wm_ink_low<true,false>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
                else wm_ink_low<false,false>(stream,op,p,down,q,d->packed,parts,nt,used,tiles);
            }
        } else
#endif
        if (d->grouped && p.batch>=64 && op.kind==Q_EXPERT_IN &&
            (p.format==1 || p.format==4 || p.format==8 || p.format==WM_MXFP4 ||
             p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8) && p.stride%64==0 && p.width%64==0 &&
            j+1<count && ops[j+1].kind==Q_EXPERT_OUT && ops[j+1].params.format==p.format) {
            const wm_op &down=ops[++j];
            wm_params q=wm_batch(&down,pos,n);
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
            if (rc!=cudaSuccess) break;
            float *parts=(float *)d->packed;
            uint *hidden=d->packed+scratch;
            uint *used=hidden+extra;
            wm_tile *tiles=(wm_tile *)(used+1);
            const float *choices=(const float *)op.y;
            rc=cudaMemsetAsync(used,0,sizeof(uint),stream);
            if (rc!=cudaSuccess) break;
            wm_route_tiles<<<experts,32,0,stream>>>(used,tiles,choices,slots);
            switch (p.format) {
            case 4:
                wm_run_experts<4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            case 8:
                wm_run_experts<8>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            case 1:
                wm_run_experts<1>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            case WM_EXPERT_NVFP4:
                wm_run_experts<WM_EXPERT_NVFP4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            case WM_MXFP8:
                wm_run_experts<WM_MXFP8>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            case WM_MXFP4:
                wm_run_experts<WM_MXFP4>(stream,op,p,down,q,d->packed,hidden,maxTiles,used,tiles);
                break;
            }
            wm_tile_reduce<<<dim3((q.stride+127)/128,p.batch),128,0,stream>>>((float *)down.out,parts,choices,q);
        } else
#ifdef WM_SM12_FP4
        if (d->tensor && (op.kind==Q_EXPERT_IN || op.kind==Q_EXPERT_OUT) &&
            (p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8)) {
            if (p.format==WM_EXPERT_NVFP4) wm_ink_project<true>(stream,op,p);
            else wm_ink_project<false>(stream,op,p);
        } else
        if (d->fp4 && op.kind==PROJECT && p.calibrated && p.format==WM_NVFP4 &&
            !p.stride && p.groups%64==0 && p.width%64==0) {
            size_t capacity=size_t(p.width)*p.batch/16*9;
            rc=reserve(d,capacity);
            if (rc!=cudaSuccess) break;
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
        } else
#endif
        if (op.kind==PROJECT && p.batch>=8 && p.groups%64==0 && p.width%32==0 &&
            (p.format==0 || p.format==2)) {
            wm_cuda_mm<<<dim3(p.groups/64,(p.batch+31)/32),128,0,stream>>>(
                (float *)op.out,(const float *)op.x,(const uint *)op.weight,p);
        } else if (op.kind==PROJECT && !p.verify && p.batch>=8 && p.groups%64==0 && p.width%32==0 &&
            (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==1 || p.format==WM_NVFP4)) {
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
            } else if ((p.format==4 || p.format==8 || p.format==1) && p.batch>=48 && p.width==256 && p.groups==8192 && !p.stride && j+1<count &&
                       ops[j+1].kind==Q_MIX_STREAMS && ops[j+1].y==op.out && ops[j+1].params.stride==4 &&
                       ops[j+1].params.width==2048 && ops[j+1].params.outStep==2048 && ops[j+1].params.xStep==8192) {
                const wm_op &mix=ops[++j];
                dim3 blocks(64,(p.batch+63)/64);
                if (p.format==4)
                    wm_cuda_tensor<4,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
                else if (p.format==8)
                    wm_cuda_tensor<8,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
                else
                    wm_cuda_tensor<1,2,false,true><<<blocks,256,0,stream>>>((float *)mix.out,a,w,p,false,(const float *)mix.x);
            } else if (p.format==1 && !p.stride && p.batch>=512 && p.width>=2048 && p.groups>=4096) {
                rc=reserve(d,size_t(p.batch)*p.width*sizeof(uint));
                if (rc!=cudaSuccess) break;
                wm_run_bf_tile(stream,out,a,w,p,d->packed);
            } else if ((p.format==WM_FRACTIONAL || (p.format==WM_NVFP4 && !d->fp4) ||
                        (d->affineHalf && (p.format==4 || p.format==8) && p.width>=512)) &&
                       wm_wide_projection(p) && (!p.kvBits || p.kvBits==32)) {
                rc=reserve(d,size_t(p.batch)*p.width*sizeof(__half));
                if (rc!=cudaSuccess) break;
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
        } else if (op.kind==PROJECT && p.batch<8 && p.format==1 && p.width==8192 && p.groups==4 && !p.stride) {
            wm_cuda_bf_gate<<<dim3(4,p.batch),256,0,stream>>>((float *)op.out,(const float *)op.x,
                (const uint *)op.weight,p);
        } else if (op.kind==PROJECT && p.batch==2 && p.format==1 && p.width%32==0 && p.groups%4==0) {
            wm_cuda_bf_pair<<<p.groups/4,dim3(32,4),0,stream>>>((float *)op.out,(const float *)op.x,
                (const uint *)op.weight,p);
        } else if (op.kind==PROJECT && d->museInt24 && p.format==WM_FRACTIONAL &&
                   p.batch<=16 && !p.stride && p.groups>=512 && p.groups%16==0 &&
                   p.width%256==0 && p.xStep%4==0) {
            rc=reserve(d,sizeof(wm_s24_block)*(p.width/256)*((p.batch+7)/8));
            if (rc!=cudaSuccess) break;
            wm_launch_s24(stream,op,p,reinterpret_cast<wm_s24_block *>(d->packed));
        } else if (op.kind==PROJECT && (p.verify || p.batch<8) && p.groups%4==0 && p.width%8==0 && p.xStep%4==0 &&
                   (p.format==WM_FRACTIONAL || p.format==4 || p.format==8 || p.format==WM_NVFP4)) {
            if (p.format==WM_FRACTIONAL) wm_run_mv<WM_FRACTIONAL>(stream,op,p);
            else if (p.format==WM_NVFP4) wm_run_mv<WM_NVFP4>(stream,op,p);
            else if (p.format==8) wm_run_mv<8>(stream,op,p);
            else wm_run_mv<4>(stream,op,p);
        } else {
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
