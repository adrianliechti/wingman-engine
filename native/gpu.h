#pragma once
#include <stddef.h>
#include "params.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { PROJECT, SCORE, SOFTMAX, MIX, ADD, GATE, Q_EMBED4, Q_RMS, Q_SILU, Q_MIX_STREAMS, Q_INJECT, Q_PLE, Q_CONV, Q_DECAY, Q_L2, Q_DELTA, Q_GATED_RMS, Q_ROPE4, Q_GATE4, Q_ROUTE, Q_EXPERT_IN, Q_EXPERT_OUT, Q_SHARED, Q_POOL, Q_INDEX_SCORE, Q_SELECT_BLOCKS, M_READ, M_WRITE, M_QKV, M_GDP, M_SQRELU, M_ROUTE, PACK_KV, DFLASH_CONV, DFLASH_TOP, DFLASH_CODES, DFLASH_EDGES, TAP, HISTORY, M_NORM, M_INDEX, M_SELECT, IK_PUSH, IK_DEPTH, IK_JOIN, IK_CONTROL, IK_CONV, IK_CLIP, IK_SOFTMAX, DS_MIX, DS_MASK, DS_CONTEXT, DS_INPUT, DS_GATE, DS_ADD, DS_PICK, IMAGE_ATTENTION, IMAGE_PATCH, IMAGE_NORM, IMAGE_GELU, IMAGE_MODULATE, IMAGE_QK, IMAGE_PACK, CAUSAL_ATTENTION, GEGLU, KERNEL_COUNT } wm_kernel;

typedef struct {
    wm_kernel kind;
    unsigned int groups, output, minPosition;
    void *out, *x, *y, *weight;
    wm_params params;
} wm_op;

// The projected gates are consumed immediately by the four-stream
// mixer. The fused write must not overwrite either of its inputs.
static inline int wm_project_streams(const wm_op *op, int remaining) {
    if (remaining < 2 || op->params.width != 256 || op->groups != 8192 || op->params.stride) return 0;
    const wm_op *mix = op+1;
    return mix->kind == Q_MIX_STREAMS && mix->y == op->out && mix->params.stride == 4 &&
           mix->params.width == 2048 && mix->params.xStep == 8192 && mix->params.outStep == 2048 &&
           mix->out != op->x && mix->out != mix->x;
}

// A Qwen residual update followed by the next four-stream RMS norm.
// Keep both outputs alive and use the normalization's own epsilon.
static inline int wm_inject_norm(const wm_op *op, int remaining) {
    if (remaining < 2 || op->output || op->groups != 4 || op->params.stride != 4) return 0;
    const wm_op *norm = op+1;
    return norm->kind == Q_RMS && !norm->output && norm->x == op->out && norm->groups == 4 &&
           norm->params.width == op->params.width && !norm->params.headsPerKV && !norm->params.yStep &&
           norm->params.xStep == op->params.outStep && norm->params.outStep == op->params.outStep;
}

// After a matched normalization, the next mixer may project back into
// the four gate slots that the residual update just consumed.
static inline int wm_next_gate(const wm_op *op, int remaining) {
    if (remaining < 3) return 0;
    const wm_op *gate = op+2;
    return gate->kind == PROJECT && !gate->output && gate->groups == 4 &&
           gate->params.format == 1 && !gate->params.stride && gate->params.width == op->params.width*4 &&
           gate->x == op[1].out && gate->params.xStep == op[1].params.outStep &&
           gate->out == op->y && gate->params.outStep == op->params.yStep;
}

// Schedule eight consecutive samples of each independent convolution
// sequence. Verification still needs a snapshot after each row.
static inline unsigned int wm_conv_tiles(const wm_op *op, wm_params p) {
    if ((p.stride != 1 && p.stride != 3) || p.batch < 8*p.stride || p.undo || op->out == op->x) return 0;
    return ((p.batch+8*p.stride-1)/(8*p.stride))*p.stride;
}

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
    // Aligned target pools start from zero. An unaligned first group
    // must read the saved partial sum before the last one replaces it.
    if (op->kind == Q_POOL && !(pos%4) && !p.headsPerKV && !p.verify && !p.undo)
        p.groups = (p.batch+3)/4;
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
static inline unsigned int wm_groups(const wm_op *op, wm_params p) {
    unsigned int count = p.position+p.first+p.batch;
    if (op->kind == M_INDEX) return count > p.stride ? count : 1;
    if (op->kind == Q_INDEX_SCORE) {
        unsigned int complete = count/4;
        return complete > p.stride ? complete : 1;
    }
    if (p.window && count>p.window) count=p.window;
    return p.groups * (op->kind == SCORE ? count : 1);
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
int wm_write(void *device, void *buffer, const void *data, size_t bytes);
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
