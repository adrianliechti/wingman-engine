#pragma once
#include <stddef.h>
#include "../kernels/common/params.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
#define WM_OP(kind, fn, graph) kind,
#include "ops.def"
#undef WM_OP
    KERNEL_COUNT
} wm_kernel;

static inline const char *wm_graph_step(wm_kernel op) {
    switch (op) {
#define WM_OP(kind, fn, graph) case kind: return graph;
#include "ops.def"
#undef WM_OP
    default: return "";
    }
}

typedef struct {
    wm_kernel kind;
    unsigned int groups, output, minPosition;
    void *out, *x, *y, *weight;
    wm_params params;
    // Independent decode uses one row for a private history operation
    // and several rows for shared projections. Zero is ordinary dispatch.
    unsigned int decodeRows;
    unsigned int offset[4]; // Metal buffer offsets in 32-bit elements
} wm_op;

// The projected gates are consumed immediately by the four-stream
// mixer. The fused write must not overwrite either of its inputs.
static inline int wm_can_project_streams(const wm_op *op, int remaining) {
    if (remaining < 2 || op->params.width != 256 || op->groups != 8192 || op->params.stride) return 0;
    const wm_op *mix = op+1;
    return mix->kind == RESIDUAL_STREAMS_MIX && mix->y == op->out && mix->params.stride == 4 &&
           mix->params.width == 2048 && mix->params.xStep == 8192 && mix->params.outStep == 2048 &&
           mix->out != op->x && mix->out != mix->x;
}

// A Qwen residual update followed by the next four-stream RMS norm.
// Keep both outputs alive and use the normalization's own epsilon.
static inline int wm_inject_norm(const wm_op *op, int remaining) {
    if (remaining < 2 || op->output || op->groups != 4 || op->params.stride != 4) return 0;
    const wm_op *norm = op+1;
    return norm->kind == NORMALIZATION_RMS && !norm->output && norm->x == op->out && norm->groups == 4 &&
           norm->params.width == op->params.width && !norm->params.headsPerKV && !norm->params.yStep &&
           norm->params.xStep == op->params.outStep && norm->params.outStep == op->params.outStep;
}

// After a matched normalization, the next mixer may project back into
// the four gate slots that the residual update just consumed.
static inline int wm_next_gate(const wm_op *op, int remaining) {
    if (remaining < 3) return 0;
    const wm_op *gate = op+2;
    return gate->kind == PROJECTION_DENSE && !gate->output && gate->groups == 4 &&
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
    return score->kind == ATTENTION_SCORE && p.indexed == WM_BLOCK_MASK &&
           !select->output && !score->output && !norm->output && !mix->output &&
           p.headsPerKV == 8 && p.width == 256 && score->groups && score->groups%8 == 0 &&
           !p.window && !p.slots && !p.bidirectional &&
           (!p.kvBits || (packed && (p.kvBits == 4 || p.kvBits == 8))) &&
           p.stride == (score->groups/8)*p.width && mix->params.stride == p.stride &&
           !mix->params.window && !mix->params.slots && mix->params.kvBits == p.kvBits &&
           norm->groups == score->groups && mix->groups == score->groups*p.width &&
           mix->params.width == p.width && mix->params.headsPerKV == p.headsPerKV &&
           select->kind == ATTENTION_SELECT_BLOCKS && select->params.stride == WM_QWEN_BUDGET/4 &&
           select->out == score->weight && norm->kind == ATTENTION_SOFTMAX && norm->x == score->out &&
           norm->x == norm->out && mix->kind == ATTENTION_MIX && mix->x == norm->out;
}

static inline unsigned int wm_qwen_pitch(const wm_op *ops, int count, int packed) {
    unsigned int pitch = 0;
    for (int j=0; j<count; j++) {
        if (ops[j].kind != ATTENTION_SCORE) continue;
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
static inline int wm_skip(const wm_op *op, int pos, int n) {
    return op->decodeRows == 1 ? op->params.position < op->minPosition :
           (unsigned int)(pos+n) <= op->minPosition;
}

static inline wm_params wm_batch(const wm_op *op, int pos, int n) {
    wm_params p = op->params;
    // A vision feed-forward slice binds its own offsets and row count
    // so the whole layer can share one dispatch and one scratch buffer.
    if (p.batch) n = p.batch;
    if (op->decodeRows == 1) {
        pos = p.position;
        n = 1;
    }
    p.position = p.origin = pos;
    p.first = op->output ? n-1 : 0;
    p.batch = p.iteration ? 1 : n-p.first;
    p.groups = op->groups;
    // Aligned target pools start from zero. An unaligned first group
    // must read the saved partial sum before the last one replaces it.
    if (op->kind == ATTENTION_POOL && !(pos%4) && !p.headsPerKV && !p.verify && !p.undo)
        p.groups = (p.batch+3)/4;
    // Match nativeGPU.batchSize. Score, softmax and mix share one
    // activation buffer with room for the keys visible in this chunk.
    if (op->kind == ATTENTION_SCORE || op->kind == ATTENTION_SOFTMAX || op->kind == ATTENTION_INKLING_SOFTMAX || op->kind == ATTENTION_MIX) {
        unsigned int heads = op->kind == ATTENTION_MIX ? p.groups/p.width : p.groups;
        unsigned int pitch = heads * (pos+n);
        if (op->kind != ATTENTION_MIX && pitch < p.outStep) p.outStep = pitch;
        if ((op->kind == ATTENTION_SOFTMAX || op->kind == ATTENTION_MIX) && pitch < p.xStep) p.xStep = pitch;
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
    if (op->kind == ATTENTION_GROUPED) return 1;
    return op->kind == CONVOLUTION_CAUSAL || op->kind == CONVOLUTION_INKLING || op->kind == RECURRENT_DELTA || op->kind == ATTENTION_POOL || op->kind == RECURRENT_GDP ? 1 : p.batch;
}
static inline unsigned int wm_groups(const wm_op *op, wm_params p) {
    unsigned int count = p.position+p.first+p.batch;
    if (op->kind == ATTENTION_MISTRAL_INDEX) return count > p.stride ? count : 1;
    if (op->kind == ATTENTION_INDEX_SCORE) {
        unsigned int complete = count/4;
        return complete > p.stride ? complete : 1;
    }
    if (p.window && count>p.window) count=p.window;
    return p.groups * (op->kind == ATTENTION_SCORE ? count : 1);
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
int wm_transfer(void *device, void *buffer, size_t offset, void *host, size_t bytes, int restore);
void *wm_contents(void *buffer);
void *wm_mapped(void *device, void *page, size_t bytes);
// A view over mutable host pages. The caller owns the mapping.
void *wm_view(void *device, void *page, size_t bytes);
size_t wm_kv_granularity(void);
void *wm_kv_reserve(size_t bytes);
int wm_kv_alias(void *base, void *src, size_t bytes, size_t page);
int wm_kv_sync(void *device);
size_t wm_kv_resize(void *base, size_t old, size_t next, size_t page);
void wm_kv_release(void *base, size_t bytes, size_t capacity, size_t page);
void wm_release(void *buffer);
int wm_write(void *device, void *buffer, const void *data, size_t bytes);
// Image batches pass NULL for ids. Rows are pixels or patches and do not
// need the token staging buffer used by the text kernels.
int wm_run(void *device, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *error);
// A request shares one presence vector and two alternating shortlists.
// An unrestricted draw uses a one-entry shortlist for the global maximum
// and the remaining space for weights and per-tile sums in token ID order.
typedef struct {
    unsigned int tiles, k;
    size_t mass, src, dst, result;
} wm_sample_plan;
static inline wm_sample_plan wm_sample_buffers(wm_sampling p) {
    wm_sample_plan b;
    b.tiles=(p.count+WM_SAMPLE_WIDTH-1)/WM_SAMPLE_WIDTH;
    b.k=p.k ? p.k : 1;
    b.mass=p.count*sizeof(unsigned int);
    b.src=b.mass+(p.k ? 0 : (p.count+b.tiles)*sizeof(float));
    b.dst=b.src+b.tiles*b.k*sizeof(wm_choice);
    b.result=b.dst+b.tiles*b.k*sizeof(wm_choice);
    return b;
}
static inline size_t wm_sampling_bytes(size_t vocab) {
    size_t tiles=(vocab+WM_SAMPLE_WIDTH-1)/WM_SAMPLE_WIDTH;
    return vocab*sizeof(unsigned int)+2*tiles*WM_SAMPLE_K*sizeof(wm_choice)+sizeof(float);
}
// Decode one token. Returns 1 for graph reuse, 0 for ordinary dispatch or
// a new capture, and -1 on error. A null sample requests full logits.
int wm_decode(void *device, const wm_op *ops, int count, const int *id, int pos,
                 float *out, size_t bytes, const wm_sampling *sample, void *work, int graph, char *error);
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
// producer writes scratch (zero stride) and KV_PACK owns the history.
static inline unsigned int wm_kv_stride(const wm_op *op) {
    if (op->kind==KV_PACK) return (op->params.stride/32)*(op->params.kvBits+1);
    if (op->kind==ATTENTION_ROPE || op->kind==PROJECTION_DENSE) return op->params.stride;
    return 0;
}

#ifdef __cplusplus
}
#endif
