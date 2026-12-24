#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "gpu.h"
#include "../kernels/portable.h"

#include "../kernels/projection/prefill.cuh"
#include "../kernels/projection/muse_int24.cuh"
#include "../kernels/projection/tensor.cuh"
#include "../kernels/projection/nvfp4.cuh"
#include "../kernels/projection/inkling.cuh"

#include "../kernels/normalization/rms.cuh"
#include "../kernels/normalization/inkling.cuh"

#include "../kernels/attention/tree.cuh"
#include "../kernels/attention/prefill.cuh"
#include "../kernels/attention/compact.cuh"
#include "../kernels/attention/decode.cuh"
#include "../kernels/attention/window.cuh"
#include "../kernels/attention/softmax.cuh"
#include "../kernels/attention/flash.cuh"
#include "../kernels/attention/muse_flash.cuh"
#include "../kernels/attention/selector.cuh"
#include "../kernels/attention/index.cuh"
#include "../kernels/attention/inkling.cuh"

#include "../kernels/convolution/causal.cuh"
#include "../kernels/convolution/inkling.cuh"

#include "../kernels/draft/dspark.cuh"

#include "../kernels/experts/route.cuh"
#include "../kernels/experts/tensor.cuh"
#include "../kernels/experts/inkling.cuh"
#include "../kernels/experts/inkling_fp4.cuh"

#include "../kernels/recurrent/delta.cuh"

#include "../kernels/residual/mistral.cuh"
#include "../kernels/residual/streams.cuh"
#include "../kernels/residual/inkling.cuh"

#include "graph.cuh"
#include "pages.cuh"

struct Device {
    DecodeGraph graph;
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
    if (d->graph.capturing) return cudaErrorMemoryAllocation;
    d->graph.clear();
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

#include "../kernels/attention/image.cuh"
#include "../kernels/attention/grouped.cuh"
#include "../kernels/attention/dispatch.cuh"
#include "../kernels/experts/dispatch.cuh"
#include "../kernels/projection/dispatch.cuh"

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
    d->tensor=cudaFuncGetAttributes(&attr,wm_projection_dense_tensor<1,2>)==cudaSuccess && attr.binaryVersion>=80 && attr.ptxVersion>=80 && (!setting || setting[0]!='0');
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
    d->graph.clear();
    if (d->tokens) cudaFree(d->tokens);
    if (d->folded) cudaFree(d->folded);
    if (d->packed) cudaFree(d->packed);
    if (d->stream) cudaStreamDestroy(d->stream);
    delete d;
}
void wm_release(void *buffer) { cudaFree(buffer); }

int wm_kv_sync(void *device) {
    return cudaStreamSynchronize(((Device *)device)->stream) == cudaSuccess ? 0 : -1;
}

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
    if (cudaMalloc(&buf, (bytes + 3) & ~(size_t)3) != cudaSuccess) {
        // Optional session and window allocations may fail. Consume the
        // reported error here so the next kernel can still run.
        cudaGetLastError();
        return nullptr;
    }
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

int wm_transfer(void *device, void *buffer, size_t offset, void *host, size_t bytes, int restore) {
    cudaStream_t stream = ((Device *)device)->stream;
    char *gpu = (char *)buffer + offset;
    cudaError_t rc = restore ? cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, stream)
                             : cudaMemcpyAsync(host, gpu, bytes, cudaMemcpyDeviceToHost, stream);
    return cudaStreamSynchronize(stream) == cudaSuccess && rc == cudaSuccess ? 0 : -1;
}

void *wm_mapped(void *, void *, size_t) { return nullptr; }

unsigned int wm_fused_prompt_limit(void *device,const wm_op *ops,int count) {
    const Device *d=(const Device *)device;
    uint limit=0;
    for (int j=0;j<count;j++) {
        if (ops[j].kind!=ATTENTION_SCORE) continue;
        // Only advertise full prompt batches when every layer bypasses
        // the dense score buffer, including after a sliding window wraps.
        if (j+2>=count || ops[j].params.indexed) return 0;
        wm_params p=wm_batch(ops+j,0,WM_FUSED_MIN);
        uint rows;
        if (wm_can_fuse_inkling(d,ops+j,p)) rows=WM_FUSED_LIMIT;
        else if (p.width==128 && p.headsPerKV==16 && wm_can_fuse_attention(d,ops,j,count,p)) rows=musePromptLimit;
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
    case PROJECTION_DENSE:
        return wm_launch_projection(d,&op,count-j,p,n);
    case ATTENTION_GROUPED:
        return wm_launch_attention_grouped(d,op,p);
    case ACTIVATION_GATE:
        return wm_launch_projection_muse_gate(d,&op,count-j,p);
    case EXPERTS_PROJECT_IN:
    case EXPERTS_PROJECT_OUT:
        return wm_launch_experts(d,&op,count-j,p);
    case ATTENTION_INDEX_SCORE:
        if (!d->attention) return {};
        return wm_launch_attention_index<true>(d,&op,count-j,p);
    case ATTENTION_SELECT_BLOCKS:
        if (!d->attention || tree) return {};
        return wm_launch_attention_blocks(d,&op,count-j,p);
    case ATTENTION_MISTRAL_INDEX:
        if (!d->attention) return {};
        return wm_launch_attention_index<false>(d,&op,count-j,p);
    case ATTENTION_MISTRAL_SELECT:
        if (!d->attention || p.position+p.batch<1024) return {};
        if (p.position+p.batch>p.stride)
            wm_attention_select_radix<false><<<p.batch,256,0,stream>>>(out,x,p);
        break;
    case ATTENTION_SCORE:
    case ATTENTION_MIX:
        return wm_launch_attention(d,ops,j,count,p,tree);
    case ATTENTION_SOFTMAX:
        if (!d->attention) return {};
        return wm_launch_attention_softmax(stream,ops,j,p,tree);
    case ATTENTION_ROPE:
        if (!tree) return {};
        wm_attention_tree_rope<<<dim3(p.groups,p.batch),32,0,stream>>>(out,x,y,p,tree);
        break;
    case RESIDUAL_MISTRAL_READ:
    case RESIDUAL_MISTRAL_WRITE: {
        if (p.verify || p.batch<32) return {};
        int steps=wm_mistral_residual(&op,count-j);
        if (!steps) return {};
        const wm_op &read=ops[j+steps-2], &norm=ops[j+steps-1];
        auto kernel=steps==3 ? wm_residual_mistral_norm<true> : wm_residual_mistral_norm<false>;
        kernel<<<p.batch,256,0,stream>>>((float *)read.x,x,y,weight,(const float *)read.y,
            (float *)norm.out,(const float *)norm.y,norm.params.eps);
        return {steps};
    }
    case RESIDUAL_STREAMS_INJECT: {
        if (p.width!=2048 || !wm_inject_norm(&op,count-j)) return {};
        const wm_op &norm=ops[j+1];
        p.eps=norm.params.eps;
        if (p.batch>=512 && !p.verify && wm_next_gate(&op,count-j)) {
            const wm_op &gate=ops[j+2];
            wm_residual_streams_inject_rms<true><<<p.batch,dim3(32,4),0,stream>>>(out,x,y,(float *)norm.out,
                (const float *)norm.y,p,(const uint *)gate.weight,(float *)gate.out);
            return {3};
        }
        if (p.batch<16)
            wm_residual_streams_inject_decode<<<dim3(p.batch,4),256,0,stream>>>(out,x,y,(float *)norm.out,(const float *)norm.y,p);
        else
            wm_residual_streams_inject_rms<false><<<p.batch,dim3(32,4),0,stream>>>(out,x,y,(float *)norm.out,(const float *)norm.y,p);
        return {2};
    }
    case NORMALIZATION_RMS:
        if (p.groups!=1) return {};
        if (p.width==2304 && p.headsPerKV==2) wm_normalization_inkling<NORMALIZATION_RMS><<<p.batch,256,0,stream>>>(out,x,y,p);
        else if (p.width==6656) wm_normalization_rms_wide<6656><<<p.batch,256,0,stream>>>(out,x,y,p);
        else if (p.width==3072) wm_normalization_rms_wide<3072><<<p.batch,256,0,stream>>>(out,x,y,p);
        else return {};
        break;
    case CONVOLUTION_CAUSAL: {
        uint tiles=wm_conv_tiles(&op,p);
        if (!tiles) return {};
        dim3 grid((p.width+127)/128,tiles);
        if (p.stride==1) wm_convolution_causal_strip<1><<<grid,128,0,stream>>>(out,x,y,p);
        else wm_convolution_causal_strip<3><<<grid,128,0,stream>>>(out,x,y,p);
        break;
    }
    case RECURRENT_DELTA:
        if (p.width!=128 || p.batch<8) return {};
        wm_recurrent_delta_scan<1,2><<<dim3(16,p.groups/128),dim3(32,4),0,stream>>>(out,x,y,weight,p);
        break;
    case RECURRENT_GDP:
        if (p.width!=128 || p.stride!=64 || p.headsPerKV!=3 || p.batch<8) return {};
        wm_recurrent_delta_scan<3,1><<<dim3(16,p.groups/64),dim3(32,4),0,stream>>>(out,x,y,weight,p);
        break;
    case RESIDUAL_INKLING_PUSH:
        if (p.width!=2304) return {};
        wm_normalization_inkling<RESIDUAL_INKLING_PUSH><<<p.batch,256,0,stream>>>(out,x,y,p);
        break;
    case RESIDUAL_INKLING_JOIN:
        if (p.width!=2304) return {};
        wm_normalization_inkling<RESIDUAL_INKLING_JOIN><<<dim3(p.batch,2),256,0,stream>>>(out,x,y,p);
        break;
    case RESIDUAL_INKLING_DEPTH:
        if (p.width!=2304) return {};
        switch (p.stride) {
        case 2: wm_residual_inkling_depth_block<2><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 3: wm_residual_inkling_depth_block<3><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 4: wm_residual_inkling_depth_block<4><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        case 5: wm_residual_inkling_depth_block<5><<<p.batch,256,0,stream>>>(out,x,y,p); break;
        default: return {};
        }
        break;
    case CONVOLUTION_INKLING:
        if (p.verify || p.batch<8) return {};
        wm_convolution_inkling_strip<<<dim3((p.width+127)/128,p.batch-2),128,0,stream>>>(out,x,y,weight,p);
        break;
    case ATTENTION_INKLING_SOFTMAX:
        if (p.width!=16 || p.stride<128) return {};
        wm_attention_inkling_softmax_warp<<<dim3(p.groups,p.batch),256,0,stream>>>(out,x,y,weight,p);
        break;
    default: return {};
    }
    return {1};
}


static float *wm_sample(cudaStream_t stream,const float *scores,wm_sampling p,void *work) {
    wm_sample_plan b=wm_sample_buffers(p);
    char *base=(char *)work;
    wm_choice *src=(wm_choice *)(base+b.src), *dst=(wm_choice *)(base+b.dst);
    float *weights=(float *)(base+b.mass), *result=(float *)(base+b.result);
    uint tiles=b.tiles, count=p.count;
    for (uint initial=1;;initial=0) {
        wm_sampling_top<<<tiles,32,0,stream>>>(dst,scores,src,(uint *)work,p,initial);
        std::swap(src,dst);
        if (tiles==1) break;
        p.count=tiles*b.k;
        tiles=(p.count+WM_SAMPLE_WIDTH-1)/WM_SAMPLE_WIDTH;
    }
    p.count=count;
    if (!p.k) wm_sampling_mass<<<b.tiles,32,0,stream>>>(weights,src,p);
    wm_sampling_draw<<<1,32,0,stream>>>(result,src,p,weights);
    return result;
}

static int wm_dispatch(void *device, const wm_tree *tree, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *error,const wm_sampling *sample=nullptr,void *work=nullptr,bool graphs=false) {
    if (n<1 || (ids && n>WM_CUDA_MAX_BATCH)) {
        snprintf(error, WM_ERROR_SIZE, "CUDA batch of %d tokens is outside 1..%d", n, WM_CUDA_MAX_BATCH);
        return -1;
    }
    Device *d=(Device *)device;
    cudaStream_t stream=d->stream;
    cudaError_t rc=cudaSetDevice(0);
    int *tokens=d->tokens;
    if (rc==cudaSuccess && ids && n>1) rc=cudaMemcpyAsync(tokens,ids,n*sizeof(int),cudaMemcpyHostToDevice,stream);
    // Layer-major execution. Stateful scans consume all token rows in order.
    auto emit=[&](int pos) -> cudaError_t {
        cudaError_t rc=cudaSuccess;
        for (int j=0; j<count && rc==cudaSuccess; j++) {
            const wm_op &op=ops[j];
            if (op.output && !logits) break;
            if (wm_skip(&op,pos,n)) continue;
            wm_params p=wm_batch(&op,pos,n);
            p.token=ids ? ids[0] : 0;
            p.decode=d->graph.capturing ? tokens : nullptr;
            Launch launch=wm_launch(d,ops,j,count,p,n,tree);
            if (launch.status!=cudaSuccess) {
                rc=launch.status;
                break;
            }
            if (launch.consumed) {
                j+=launch.consumed-1;
            } else {
                dim3 grid(wm_groups(&op,p),wm_rows(&op,p));
                dim3 threads(32);
                if (op.kind==RESIDUAL_STREAMS_INJECT || op.kind==RESIDUAL_MISTRAL_READ || op.kind==RESIDUAL_MISTRAL_WRITE || op.kind==RECURRENT_GDP_QKV)
                    threads.x=256;
#define LAUNCH(kind, name) case kind: name<<<grid,threads,0,stream>>>((float *)op.out, \
        (const float *)op.x, (const float *)op.y, (const uint *)op.weight, p, \
        (kind==EMBEDDING_STREAMS || kind==DRAFT_DFLASH_TOP) && n>1 ? tokens : nullptr); break
                switch (op.kind) {
#define WM_OP(kind, fn, graph) LAUNCH(kind, fn);
#include "ops.def"
#undef WM_OP
                    default: break;
                }
#undef LAUNCH
            }
            rc=cudaGetLastError();
        }
        return rc;
    };
    // Keep both copies and the request-specific draw outside capture.
    bool replayed=false;
    int step[2]={ids ? ids[0] : 0,pos};
    if (rc==cudaSuccess && graphs) {
        rc=cudaMemcpyAsync(tokens,step,sizeof(step),cudaMemcpyHostToDevice,stream);
        if (rc==cudaSuccess) rc=d->graph.run(stream,ops,count,pos,replayed,emit);
    } else if (rc==cudaSuccess) rc=emit(pos);
    if (logits && rc==cudaSuccess) {
        const float *scores=(const float *)ops[count-1].out;
        if (sample) {
            scores=wm_sample(stream,scores,*sample,work);
            rc=cudaGetLastError();
        }
        if (rc==cudaSuccess) rc=cudaMemcpyAsync(logits,scores,bytes,cudaMemcpyDeviceToHost,stream);
    }
    cudaError_t sync = cudaStreamSynchronize(stream);
    if (rc==cudaSuccess) rc = sync;
    if (rc==cudaSuccess) return replayed ? 1 : 0;
    snprintf(error, WM_ERROR_SIZE, "CUDA execution failed: %s", cudaGetErrorString(rc));
    return -1;
}

int wm_run(void *device,const wm_op *ops,int count,const int *ids,int n,int pos,
           float *logits,size_t bytes,char *error) {
    return wm_dispatch(device,nullptr,ops,count,ids,n,pos,logits,bytes,error);
}

int wm_decode(void *device,const wm_op *ops,int count,const int *id,int pos,
                 float *out,size_t bytes,const wm_sampling *sample,void *work,int graph,char *error) {
    return wm_dispatch(device,nullptr,ops,count,id,1,pos,out,bytes,error,sample,work,graph);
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
        wm_attention_tree_keep<<<(p.stride+255)/256,256,0,stream>>>((uint *)op.out,p,rows);
    }
    cudaError_t rc=cudaGetLastError();
    return cudaStreamSynchronize(stream)==cudaSuccess && rc==cudaSuccess ? 0 : -1;
}
