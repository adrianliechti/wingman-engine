//go:build cgo && kerneltest

#include "native/gpu.h"
#include "native/kernels.metal"
#include "native/qwen4.metal"
#include "native/mistral.metal"
#include "native/inkling.metal"
#include "native/dflash.metal"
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

void *wm_mapped(void *, void *, size_t) { return nullptr; }

unsigned int wm_prompt_pitch(void *, const wm_op *, int) { return 0; }
unsigned int wm_fused_prompt_limit(void *, const wm_op *, int) { return 0; }

int wm_write(void *, void *buffer, const void *data, size_t bytes) {
    memcpy(buffer, data, bytes);
    return 0;
}

int wm_run(void *, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *) {
    static const decltype(&wm_project) kernels[] = {wm_project,
        wm_score, wm_softmax, wm_mix, wm_add, wm_gate,
        wm_embed4, wm_rms, wm_silu, wm_mix_streams, wm_inject, wm_ple, wm_conv, wm_decay, wm_l2, wm_delta, wm_gated_rms, wm_rope4, wm_gate4, wm_route, wm_expert_in, wm_expert_out, wm_shared, wm_pool, wm_index_score, wm_select_blocks, wm_m_read, wm_m_write, wm_m_qkv, wm_m_gdp, wm_m_sqrelu, wm_m_route, wm_pack_kv, wm_dflash_conv, wm_dflash_top, wm_dflash_codes, wm_dflash_edges, wm_tap, wm_history, wm_m_norm, wm_m_index, wm_m_select, wm_ik_push, wm_ik_depth, wm_ik_join, wm_ik_control, wm_ik_conv, wm_ik_clip, wm_ik_softmax, wm_ds_mix, wm_ds_mask, wm_ds_context, wm_ds_input, wm_ds_gate, wm_ds_add, wm_ds_pick, wm_image_attention, wm_image_patch, wm_image_norm, wm_image_gelu, wm_image_modulate, wm_image_qk, wm_image_pack, wm_causal_attention, wm_geglu};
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
