#pragma once
#include <stddef.h>
#include "params.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { PROJECT, SCORE, SOFTMAX, MIX, ADD, GATE, Q_EMBED4, Q_RMS, Q_SILU, Q_MIX_STREAMS, Q_INJECT, Q_PLE, Q_CONV, Q_DECAY, Q_L2, Q_DELTA, Q_GATED_RMS, Q_ROPE4, Q_GATE4, Q_ROUTE, Q_EXPERT_IN, Q_EXPERT_OUT, Q_SHARED, Q_POOL, Q_INDEX_SCORE, Q_SELECT_BLOCKS, M_READ, M_WRITE, M_QKV, M_GDP, M_SQRELU, M_ROUTE, PACK_KV, DFLASH_CONV, DFLASH_TOP, DFLASH_CODES, DFLASH_EDGES, TAP, HISTORY, M_NORM, M_INDEX, M_SELECT, IK_PUSH, IK_DEPTH, IK_JOIN, IK_CONTROL, IK_CONV, IK_CLIP, IK_SOFTMAX, DS_MIX, DS_MASK, DS_CONTEXT, DS_INPUT, DS_GATE, DS_ADD, DS_PICK, IMAGE_ATTENTION, IMAGE_PATCH, IMAGE_NORM, IMAGE_GELU, IMAGE_MODULATE, IMAGE_QK, IMAGE_PACK, KERNEL_COUNT } wm_kernel;

typedef struct {
    wm_kernel kind;
    unsigned int groups, output;
    void *out, *x, *y, *weight;
    wm_params params;
} wm_op;

// All three passes must agree on the pitch when reusing a bounded
// score buffer. Only the validated Qwen4 block selection can do this.
static inline int wm_qwen_triplet(const wm_op *score, int packed) {
    const wm_op *select = score-1, *norm = score+1, *mix = score+2;
    const wm_params p = score->params;
    return score->kind == SCORE && p.indexed == WM_BLOCK_MASK &&
           !select->output && !score->output && !norm->output && !mix->output &&
           p.headsPerKV == 8 && p.width == 256 && score->groups && score->groups%8 == 0 &&
           !p.window && !p.slots && !p.bidirectional &&
           (!p.kvBits || (packed && (p.kvBits == 4 || p.kvBits == 8))) &&
           p.stride == (score->groups/8)*p.width && mix->params.stride == p.stride &&
           !mix->params.window && !mix->params.slots && mix->params.kvBits == p.kvBits &&
           norm->groups == score->groups && mix->groups == score->groups*p.width &&
           mix->params.width == p.width && mix->params.headsPerKV == p.headsPerKV &&
           select->kind == Q_SELECT_BLOCKS && select->params.stride == WM_QWEN_BUDGET/4 &&
           select->out == score->weight && norm->kind == SOFTMAX && norm->x == score->out &&
           norm->x == norm->out && mix->kind == MIX && mix->x == norm->out;
}

static inline unsigned int wm_qwen_pitch(const wm_op *ops, int count, int packed) {
    unsigned int pitch = 0;
    for (int j=0; j<count; j++) {
        if (ops[j].kind != SCORE) continue;
        if (j==0 || j+2>=count || !wm_qwen_triplet(ops+j,packed)) return 0;
        unsigned int width = ops[j].groups * WM_QWEN_COMPACT;
        if (width>pitch) pitch = width;
    }
    return pitch;
}

unsigned int wm_prompt_pitch(void *device, const wm_op *ops, int count);
// A nonzero limit means all attention layers can run prompt batches
// of at least WM_FUSED_MIN rows without a full batch of dense scores.
#define WM_FUSED_MIN 32u
// Bound the temporary FP16 K/V copy at 512 MiB for Inkling's eight
// 128-wide KV heads. The two-head Muse path has a separate limit.
#define WM_FUSED_LIMIT 131072u
unsigned int wm_fused_prompt_limit(void *device, const wm_op *ops, int count);

// Layer-major dispatch. The output mixer and vocabulary head only see the
// last row. Stateful scans handle all rows inside a single invocation.
static inline wm_params wm_batch(const wm_op *op, int pos, int n) {
    wm_params p = op->params;
    p.position = p.origin = pos;
    p.first = op->output ? n-1 : 0;
    p.batch = p.iteration ? 1 : n-p.first;
    p.groups = op->groups;
    // Match nativeGPU.batchSize. Score, softmax and mix share one
    // activation buffer with room for the keys visible in this chunk.
    if (op->kind == SCORE || op->kind == SOFTMAX || op->kind == IK_SOFTMAX || op->kind == MIX) {
        unsigned int heads = op->kind == MIX ? p.groups/p.width : p.groups;
        unsigned int pitch = heads * (pos+n);
        if (op->kind != MIX && pitch < p.outStep) p.outStep = pitch;
        if ((op->kind == SOFTMAX || op->kind == MIX) && pitch < p.xStep) p.xStep = pitch;
    }
    // The first window contains every causal key and needs no gather.
    if (p.indexed == WM_SELECTED_KEYS && p.position+p.batch <= p.window) p.indexed = 0;
    if (p.streams > 1) {
        // Independent projections of consecutive residual streams.
        p.batch *= p.streams;
        p.xStep /= p.streams;
        p.outStep /= p.streams;
    }
    return p;
}
static inline unsigned int wm_rows(const wm_op *op, wm_params p) {
    // Image attention already tiles the entire grid over the X dimension.
    if (op->kind == IMAGE_ATTENTION) return 1;
    return op->kind == Q_CONV || op->kind == IK_CONV || op->kind == Q_DELTA || op->kind == Q_POOL || op->kind == M_GDP ? 1 : p.batch;
}
static inline unsigned int wm_groups(const wm_op *op, unsigned int position) {
    if (op->kind == M_INDEX) return position+1 > op->params.stride ? position+1 : 1;
    if (op->kind == Q_INDEX_SCORE) {
        unsigned int complete = (position + 1) / 4;
        return complete > op->params.stride ? complete : 1;
    }
    unsigned int count = position+1;
    if (op->params.window && count>op->params.window) count=op->params.window;
    return op->groups * (op->kind == SCORE ? count : 1);
}

enum { WM_ERROR_SIZE = 1024 };
#ifdef __APPLE__
typedef struct {
    double encode_seconds, gpu_seconds;
    unsigned int buffers, dispatches, tiled, timed;
} wm_metal_stats;
wm_metal_stats wm_metal_reset_stats(void *device);
enum { WM_MULTIROW = 1, WM_ATTN = 2, WM_RESIDUAL = 4, WM_WIDE = 8 };
void wm_metal_tune(void *device, unsigned int flags);
#endif
// Bytes available for caching repeated diffusion weights after workspace headroom.
size_t wm_image_budget(void *device);
void *wm_open(const char *source, char *error);
void wm_close(void *device);
void *wm_buffer(void *device, const void *data, size_t bytes);
int wm_copy(void *device, void *dst, size_t dst_offset, void *src, size_t src_offset, size_t bytes);
void *wm_contents(void *buffer);
void *wm_mapped(void *device, void *page, size_t bytes);
void wm_release(void *buffer);
int wm_write(void *buffer, const float *data, size_t bytes);
// Image batches pass NULL for ids. Rows are pixels or patches and do not
// need the token staging buffer used by the text kernels.
int wm_run(void *device, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *error);
int wm_verify_tree(void *device, const wm_op *ops, int count, const int *ids, int n, int pos,
                   const unsigned char *parent, float *logits, size_t bytes, char *error);
int wm_keep_path(void *device, const wm_op *ops, int count, int pos, const unsigned char *path, int n);

static inline int wm_build_tree(wm_tree *tree, const unsigned char *parent, int n) {
    if (n<2 || n>WM_TREE_ROWS || parent[0]) return 0;
    tree->count=n;
    tree->depth[0]=tree->path[0][0]=0;
    for (int i=1;i<n;i++) {
        int prev=parent[i];
        if (prev>=i) return 0;
        tree->depth[i]=tree->depth[prev]+1;
        for (int j=0;j<tree->depth[i];j++) tree->path[i][j]=tree->path[prev][j];
        tree->path[i][tree->depth[i]]=i;
    }
    return 1;
}

static inline int wm_valid_path(const unsigned char *path, int n) {
    if (n<1 || n>WM_TREE_ROWS || path[0]) return 0;
    for (int i=1;i<n;i++) if (path[i]<=path[i-1] || path[i]>=WM_TREE_ROWS) return 0;
    return 1;
}

// Count actual 32-bit words per cache row. With packed KV the original
// producer writes scratch (zero stride) and PACK_KV owns the history.
static inline unsigned int wm_kv_stride(const wm_op *op) {
    if (op->kind==PACK_KV) return (op->params.stride/32)*(op->params.kvBits+1);
    if (op->kind==Q_ROPE4 || op->kind==PROJECT) return op->params.stride;
    return 0;
}

#ifdef __cplusplus
}
#endif
