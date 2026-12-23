//go:build cgo && kerneltest

#include "gpu.h"
#include "../kernels/portable.h"
#include <cstdlib>

// Exercise the real op list, weights, cache offsets and shader arithmetic.
// This is compiled only for the offline parity test.
void *wm_open(const char *, char *) { return malloc(1); }
size_t wm_image_budget(void *) { return 0; }
void wm_close(void *device) { free(device); }
void wm_release(void *p) { free(p); }

void *wm_buffer(void *, const void *data, size_t bytes) {
    char *buf = (char *)calloc(1, bytes + 3);
    if (!buf) return nullptr;
    if (data) memcpy(buf, data, bytes);
    return buf;
}

int wm_copy(void *device, void *dst, size_t d, void *src, size_t s, size_t bytes) {
    memcpy((char *)dst+d,(char *)src+s,bytes); return 0;
}

void *wm_contents(void *buffer) { return buffer; }

int wm_transfer(void *, void *buffer, size_t offset, void *host, size_t bytes, int restore) {
    char *data = (char *)buffer + offset;
    if (restore) memcpy(data, host, bytes);
    else memcpy(host, data, bytes);
    return 0;
}

void *wm_mapped(void *, void *, size_t) { return nullptr; }
void *wm_view(void *, void *page, size_t) { return page; }

unsigned int wm_prompt_pitch(void *, const wm_op *, int) { return 0; }
unsigned int wm_fused_prompt_limit(void *, const wm_op *, int) { return 0; }

int wm_decode(void *,const wm_op *,int,const int *,int,float *,size_t,const wm_sampling *,void *,int,char *error) {
    strcpy(error,"device sampling requires CUDA or Metal");
    return -1;
}

int wm_write(void *, void *buffer, const void *data, size_t bytes) {
    memcpy(buffer, data, bytes);
    return 0;
}

int wm_run(void *, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *) {
    static const decltype(&wm_projection_dense) kernels[] = {
#define WM_OP(kind, fn, graph) fn,
#include "ops.def"
#undef WM_OP
    };
    for (int j = 0; j < count; j++) {
        const wm_op &op = ops[j];
        if (op.output && !logits) break;
        if ((uint)(pos+n)<=op.minPosition) continue;
        wm_params batch = wm_batch(&op, pos, n);
        for (uint t = 0; t < wm_rows(&op,batch); t++) {
            uint i = batch.first+t;
            wm_params p = batch;
            p.position = pos+(p.bidirectional ? n-1 : i);
            p.token = ids ? ids[p.streams>1 ? i/p.streams : i] : 0;
            for (uint r = 0; r < wm_groups(&op,batch); r++) {
                kernels[op.kind]((float *)op.out+i*p.outStep, (const float *)op.x+i*p.xStep,
                                 (const float *)op.y+i*p.yStep, (const uint *)op.weight+i*p.wStep, p, r);
            }
        }
    }
    if (logits) memcpy(logits, ops[count-1].out, bytes);
    return 0;
}
