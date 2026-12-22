//go:build !kerneltest && cgo

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <dispatch/dispatch.h>

#include "native/gpu.h"
#include <time.h>
#include <unistd.h>

enum { GROUP_SLOTS = KERNEL_COUNT, GROUP_PROJECT, GROUP_REDUCE, PROJECT_MM, PROJECT_STREAMS, PROJECT_SMALL, PROJECT_HALF,
       HALF_INPUT, PROJECT_FRACTIONAL, PROJECT_NVFP4, GATE_FRACTIONAL, GATE_NVFP4,
       COMPACT_ROUTES, EXPERT_GATE, EXPERT_MM, EXPERT_Q4_GATE, EXPERT_Q4_DOWN, SCORE_MM,
       INDEX_TILE, INDEX_MATRIX, INDEX_NORMS, REFINE_INDEX, SELECT_RADIX, RANK_BLOCKS, SCORE_BLOCKS, SOFTMAX_BLOCKS, MIX_BLOCKS, IMAGE_UNPACK, IMAGE_TILE, PROJECT_FRAGMENT, MIX_GQA, CONV8,
       PROJECT4, PROJECT_BLOCK2, PROJECT_BLOCK3, PROJECT_BLOCK4, EXPERT_IN4, PROJECT_MIX4, DELTA128, DELTA_PAIR, M_GDP_PAIR, MIX_VALUES, SCORE_GQA, DECODE_GQA, M_SCORES, M_VALUES,
       MUSE_SCORES, MUSE_VALUES, TREE_ROPE, TREE_SOFTMAX, TREE_PACKED_MIX, MUSE_MIX_PROMPT, SOFTMAX_WIDE, RMS_WIDE, INJECT_RMS, RESIDUAL_NORM, WIDE_BF16, METAL_COUNT };

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[METAL_COUNT];
    id<MTLBuffer> links, parts, halfInput, imageWeight, indexNorms;
    bool imageMM;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    id weights; // MTLResidencySet on macOS 15 and newer
    dispatch_queue_t prefetch;
#endif
    bool grouped;
    unsigned int flags;
    bool profile;
    wm_metal_stats stats;
} WMMetal;

void wm_metal_tune(void *device, unsigned int flags) {
    ((WMMetal *)device)->flags = flags;
}

// Only the benchmark enables profiling. Read completed command buffers
// without adding synchronization points inside the graph.
wm_metal_stats wm_metal_reset_stats(void *device) {
    WMMetal *m = device;
    wm_metal_stats previous = m->stats;
    m->stats = (wm_metal_stats){0};
    m->profile = true;
    return previous;
}

// Hint each mapping while its checksum reads are still in the file cache.
// Serialize the Metal calls off the loader thread so the next weight can
// be validated in parallel. Normal command buffers manage residency after
// the first dispatch.
static void wm_prefetch_weight(WMMetal *m, id<MTLBuffer> buf) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if (!buf || !m->device.hasUnifiedMemory ||
            m->device.currentAllocatedSize > m->device.recommendedMaxWorkingSetSize) return;
        if (!m->prefetch) {
            const char *setting = getenv("WINGMAN_METAL_RESIDENCY");
            if (setting && strcmp(setting, "0") == 0) return;
            MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
            m->weights = [m->device newResidencySetWithDescriptor:desc error:NULL];
            [desc release];
            if (!m->weights) return;
            m->prefetch = dispatch_queue_create("wingman.weights", DISPATCH_QUEUE_SERIAL);
        }
        id<MTLResidencySet> weights = m->weights;
        dispatch_async(m->prefetch, ^{
            @autoreleasepool {
                [weights addAllocation:buf];
                [weights commit];
                [weights requestResidency];
            }
        });
    }
#endif
}

// Also drain pending work if loading fails or the engine closes unused.
// The Go owner unmaps the files only after wm_close returns.
static void wm_finish_prefetch(WMMetal *m) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if (!m->prefetch) return;
        id<MTLResidencySet> weights = m->weights;
        dispatch_sync(m->prefetch, ^{ [weights endResidency]; });
        dispatch_release(m->prefetch);
        [m->weights release];
        m->prefetch = NULL;
        m->weights = nil;
    }
#endif
}

void wm_close(void *device) {
    WMMetal *m = device;
    wm_finish_prefetch(m);
    for (int i = 0; i < METAL_COUNT; i++) [m->pipeline[i] release];
    [m->links release];
    [m->parts release];
    [m->halfInput release];
    [m->imageWeight release];
    [m->indexNorms release];
    [m->queue release];
    [m->device release];
    free(m);
}

void *wm_open(const char *source, char *error) {
    @autoreleasepool {
        WMMetal *m = calloc(1, sizeof *m);
        if (!m) {
            snprintf(error, WM_ERROR_SIZE, "Metal context allocation failed");
            return NULL;
        }
        m->device = MTLCreateSystemDefaultDevice();
        m->queue = [m->device newCommandQueue];
        if (!m->queue) {
            snprintf(error, WM_ERROR_SIZE, "no Metal device or command queue available");
            wm_close(m);
            return NULL;
        }
        NSError *err = nil;
        NSString *text = [NSString stringWithUTF8String:source];
        bool matrix = false;
        if (@available(macOS 11.0, *)) {
            matrix = [m->device supportsFamily:MTLGPUFamilyApple7];
        }
        if (matrix) text = [@"#define WM_MATRIX 1\n" stringByAppendingString:text];
        m->imageMM = matrix && MPSSupportsMTLDevice(m->device);
        const char *compare = getenv("WM_COMPARE");
        bool experiments = compare && strcmp(compare, "1") == 0;
        if (experiments) text = [@"#define WM_EXPERIMENTS 1\n" stringByAppendingString:text];
        id<MTLLibrary> lib = [m->device newLibraryWithSource:text options:nil error:&err];
        if (!lib) {
            snprintf(error, WM_ERROR_SIZE, "Metal compilation failed: %s", err.localizedDescription.UTF8String);
            wm_close(m);
            return NULL;
        }
        NSString *names[METAL_COUNT] = {
            @"wm_project", @"wm_score",
            @"wm_softmax", @"wm_mix", @"wm_add", @"wm_gate",
            @"wm_embed4",
            @"wm_rms",
            @"wm_silu",
            @"wm_mix_streams",
            @"wm_inject",
            @"wm_ple",
            @"wm_conv",
            @"wm_decay",
            @"wm_l2",
            @"wm_delta",
            @"wm_gated_rms",
            @"wm_rope4",
            @"wm_gate4",
            @"wm_route",
            @"wm_expert_in",
            @"wm_expert_out",
            @"wm_shared", @"wm_pool", @"wm_index_score", @"wm_select_blocks",
            @"wm_m_read", @"wm_m_write", @"wm_m_qkv", @"wm_m_gdp", @"wm_m_sqrelu", @"wm_m_route", @"wm_pack_kv", @"wm_dflash_conv", @"wm_dflash_top", @"wm_dflash_codes", @"wm_dflash_edges", @"wm_tap", @"wm_history", @"wm_m_norm", @"wm_m_index", @"wm_m_select",
            @"wm_ik_push", @"wm_ik_depth", @"wm_ik_join", @"wm_ik_control", @"wm_ik_conv", @"wm_ik_clip", @"wm_ik_softmax",
            @"wm_ds_mix", @"wm_ds_mask", @"wm_ds_context", @"wm_ds_input", @"wm_ds_gate", @"wm_ds_add", @"wm_ds_pick",
            @"wm_image_attention", @"wm_image_patch", @"wm_image_norm", @"wm_image_gelu",
            @"wm_image_modulate", @"wm_image_qk",
            @"wm_image_pack", @"wm_causal_attention", @"wm_geglu",
            @"wm_group_slots", @"wm_group_project", @"wm_group_reduce", @"wm_project_mm", @"wm_project_streams", @"wm_project_small", @"wm_project_half",
            @"wm_half_input", @"wm_project_fractional", @"wm_project_nvfp4",
            @"wm_gate_fractional", @"wm_gate_nvfp4", @"wm_compact_routes",
            @"wm_expert_gate", @"wm_expert_mm", @"wm_expert_q4_gate", @"wm_expert_q4_down",
            @"wm_score_mm", @"wm_index_tile", @"wm_index_matrix", @"wm_index_norms", @"wm_refine_index", @"wm_select_radix", @"wm_rank_blocks", @"wm_score_blocks",
            @"wm_softmax_blocks", @"wm_mix_blocks", @"wm_image_unpack", @"wm_image_tile", @"wm_project_fragment", @"wm_mix_gqa", @"wm_conv8",
            @"wm_project4", @"wm_project_block2", @"wm_project_block3", @"wm_project_block4", @"wm_expert_in4", @"wm_project_mix4", @"wm_delta128", @"wm_delta_pair", @"wm_m_gdp_pair", @"wm_mix_values", @"wm_score_gqa", @"wm_decode_gqa", @"wm_m_scores", @"wm_m_values",
            @"wm_muse_scores", @"wm_muse_values", @"wm_tree_rope", @"wm_tree_softmax", @"wm_tree_packed_mix", @"wm_muse_mix_prompt", @"wm_softmax_wide",
            @"wm_rms_wide", @"wm_inject_rms", @"wm_residual_norm", @"wm_wide_bf16"
        };
        for (int i = 0; i < METAL_COUNT; i++) {
            if (i >= PROJECT_MM && i <= PROJECT_FRAGMENT && !matrix) continue;
            if (i >= RESIDUAL_NORM && !experiments) continue;
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn) m->pipeline[i] = [m->device newComputePipelineStateWithFunction:fn error:&err];
            [fn release];
            if (!m->pipeline[i] || m->pipeline[i].threadExecutionWidth != 32 ||
                (i >= PROJECT_MM && i <= SCORE_MM && m->pipeline[i].maxTotalThreadsPerThreadgroup < 128)) {
                snprintf(error, WM_ERROR_SIZE, "Metal pipeline %s: %s", names[i].UTF8String,
                         err ? err.localizedDescription.UTF8String : "requires a 32-lane SIMD group");
                [lib release];
                wm_close(m);
                return NULL;
            }
        }
        [lib release];
        const char *grouped = getenv("WINGMAN_METAL_GROUPED");
        m->grouped = !grouped || strcmp(grouped, "0") != 0;
        m->flags = WM_MULTIROW | WM_ATTN;
        return m;
    }
}

size_t wm_image_budget(void *device) {
    id<MTLDevice> gpu=((WMMetal *)device)->device;
    size_t limit=gpu.recommendedMaxWorkingSetSize, used=gpu.currentAllocatedSize;
    return limit>used ? (limit-used)*3/4 : 0;
}

void *wm_buffer(void *device, const void *data, size_t bytes) {
    @autoreleasepool {
        WMMetal *m = device;
        size_t length = (bytes + 3) & ~(size_t)3;
        if (length > m->device.maxBufferLength) return NULL;
        id<MTLBuffer> buf = [m->device newBufferWithLength:length options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        char *p = buf.contents;
        if (data) memcpy(p, data, bytes);
        return buf;
    }
}

int wm_copy(void *device, void *dst, size_t d, void *src, size_t s, size_t bytes) {
    memcpy((char *)[(id<MTLBuffer>)dst contents]+d,(char *)[(id<MTLBuffer>)src contents]+s,bytes); return 0;
}

void *wm_contents(void *buffer) { return [(id<MTLBuffer>)buffer contents]; }

// The Go owner retains the mapping until after this buffer is released.
// The OS rounds each mmap to whole pages as required by Metal.
void *wm_mapped(void *device, void *page, size_t bytes) {
    @autoreleasepool {
        WMMetal *m = device;
        size_t align = (size_t)getpagesize();
        size_t size = (bytes + align - 1) / align * align;
        id<MTLBuffer> buf = [m->device newBufferWithBytesNoCopy:page length:size
            options:MTLResourceStorageModeShared deallocator:nil];
        wm_prefetch_weight(m, buf);
        return buf;
    }
}

void wm_release(void *buffer) { [(id<MTLBuffer>)buffer release]; }

int wm_write(void *device, void *buffer, const void *data, size_t bytes) {
    memcpy([(id<MTLBuffer>)buffer contents], data, bytes);
    return 0;
}

// Group only matching packed gate/up and down projections. The scratch
// lives for the engine lifetime and grows only with the largest seen chunk.
static bool wm_grouped_experts(WMMetal *m, id<MTLComputeCommandEncoder> enc,
                               const wm_op *op, int pos, int n) {
    wm_params p = wm_batch(op, pos, n);
    unsigned int slots = n * (p.yStep / 2);
    bool mm = m->pipeline[EXPERT_MM] && (n >= 32 || p.format == WM_MXFP4) &&
              p.width % 32 == 0 && p.stride % 32 == 0;
    if (!mm && (n > 64 || p.format != 4)) return false;
    unsigned int experts = p.elements / ((p.format == WM_MXFP4 ? 1 : 2)*p.width*p.stride);
    // At most one partially filled tile per active expert.
    unsigned int tiles = (slots + 31*MIN(experts,slots))/32;
    size_t links = (mm ? (tiles+1)*34 : slots*4)*sizeof(uint32_t);
    size_t bytes = (size_t)slots * p.width * sizeof(float);
    if (m->links.length < links) {
        [m->links release];
        m->links = [m->device newBufferWithLength:links options:MTLResourceStorageModePrivate];
    }
    if (m->parts.length < bytes) {
        [m->parts release];
        m->parts = [m->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }
    if (!m->links || !m->parts) return false;
    MTLSize threads = MTLSizeMake(mm ? 128 : 32, 1, 1);
    [enc setBuffer:m->links offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)op->y offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setComputePipelineState:m->pipeline[mm ? COMPACT_ROUTES : GROUP_SLOTS]];
    [enc dispatchThreadgroups:MTLSizeMake(mm ? 1 : experts, 1, 1) threadsPerThreadgroup:threads];

    unsigned int up = GROUP_PROJECT, down = GROUP_PROJECT;
    if (mm) {
        down = p.format == 4 ? EXPERT_Q4_DOWN : EXPERT_MM;
        up = p.format == WM_MXFP4 ? EXPERT_MM : p.format == 4 ? EXPERT_Q4_GATE : EXPERT_GATE;
    }
    [enc setComputePipelineState:m->pipeline[up]];
    [enc setBuffer:(id<MTLBuffer>)op->out offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)op->weight offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(mm ? p.stride/32 : p.stride, mm ? tiles : slots, 1) threadsPerThreadgroup:threads];

    ++op;
    p = wm_batch(op, pos, n);
    if (up != down) [enc setComputePipelineState:m->pipeline[down]];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setBuffer:m->parts offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)op->weight offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(mm ? p.stride/32 : p.stride, mm ? tiles : slots, 1) threadsPerThreadgroup:threads];

    [enc setComputePipelineState:m->pipeline[GROUP_REDUCE]];
    [enc setBuffer:(id<MTLBuffer>)op->out offset:0 atIndex:0];
    [enc setBuffer:m->parts offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((p.stride+31)/32, n, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    if (m->profile) m->stats.dispatches += 4;
    return true;
}

// Packed Qwen prompts can share the unpacked keys and values even before
// compaction starts. Keep ring caches, verification and indirect keys on
// their existing paths.
static bool wm_packed_gqa(wm_params p) {
    return (p.kvBits == 4 || p.kvBits == 8) && p.batch >= 8 && !p.verify &&
           p.width == 256 && p.headsPerKV == 8 && !p.window && !p.slots &&
           !p.bidirectional && p.indexed != WM_SELECTED_KEYS;
}

// Muse's dense projections can keep a whole prompt batch even when the
// score buffer only fits a few queries. All three passes must use the
// same slice. Only query input and mixed output advance between slices.
static bool wm_sliceable_attention(WMMetal *m, const wm_op *op) {
    const wm_op *soft = op+1, *mix = op+2;
    wm_params p = op->params, q = mix->params;
    return (m->flags & WM_ATTN) && m->pipeline[SCORE_MM] &&
           op->kind == SCORE && soft->kind == SOFTMAX && mix->kind == MIX &&
           !op->output && !soft->output && !mix->output &&
           !p.indexed && !p.verify && !p.bidirectional && !p.kvBits &&
           !q.indexed && !q.verify && !q.bidirectional && !q.kvBits &&
           p.width == 128 && p.headsPerKV && p.headsPerKV%4 == 0 &&
           op->groups && op->groups%p.headsPerKV == 0 &&
           p.xStep == op->groups*p.width && p.outStep >= op->groups &&
           p.stride == p.xStep/p.headsPerKV && p.stride == q.stride &&
           p.window == soft->params.window && p.window == q.window && p.slots == q.slots &&
           q.width == p.width && q.headsPerKV == p.headsPerKV &&
           soft->groups == op->groups && mix->groups == p.xStep && q.outStep == p.xStep &&
           soft->params.xStep == p.outStep && soft->params.outStep == p.outStep && q.xStep == p.outStep &&
           op->out == soft->out && op->out == soft->x && op->out == mix->x;
}

unsigned int wm_fused_prompt_limit(void *device, const wm_op *ops, int count) {
    unsigned int limit = 0;
    for (int j = 0; j < count; j++) {
        if (ops[j].kind != SCORE) continue;
        if (j+2 >= count || !wm_sliceable_attention(device, ops+j)) return 0;
        unsigned int rows = ops[j].params.outStep / ops[j].groups;
        limit = limit ? MIN(limit, rows) : rows;
    }
    return limit;
}

unsigned int wm_prompt_pitch(void *device, const wm_op *ops, int count) {
    WMMetal *m = device;
    return (m->flags & WM_ATTN) && m->pipeline[SCORE_BLOCKS] ? wm_qwen_pitch(ops,count,1) : 0;
}

// The matrix scores are temporary and may only feed the block selector.
// Stand-alone score requests and short tails retain the exact dot kernel.
static bool wm_matrix_index(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, wm_params p) {
    const wm_op *select = op + 1;
    if (!(m->flags & WM_ATTN) || !m->pipeline[INDEX_MATRIX] || p.position < 8192 || p.batch < 64 ||
        p.batch % 8 || p.verify || p.width != 128 || p.headsPerKV != 4 || p.xStep != 512 || p.yStep ||
        p.first || op->output || select->kind != (op->kind == M_INDEX ? M_SELECT : Q_SELECT_BLOCKS) ||
        select->x != op->out || select->params.xStep != p.outStep || select->params.stride != p.stride ||
        m->pipeline[INDEX_NORMS].maxTotalThreadsPerThreadgroup < 256 ||
        m->pipeline[REFINE_INDEX].maxTotalThreadsPerThreadgroup < 256)
        return false;
    if (!m->indexNorms) {
        m->indexNorms = [m->device newBufferWithLength:256 * sizeof(float)
                                               options:MTLResourceStorageModePrivate];
        if (!m->indexNorms) return false;
    }
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setComputePipelineState:m->pipeline[INDEX_NORMS]];
    [enc setBuffer:m->indexNorms offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->y offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:m->pipeline[INDEX_MATRIX]];
    [enc setBuffer:(id<MTLBuffer>)op->out offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)op->y offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(op->kind == M_INDEX ? op->weight : op->x) offset:0 atIndex:3];
    unsigned int keys = (p.position + p.batch) / (op->kind == M_INDEX ? 1 : 4);
    [enc dispatchThreadgroups:MTLSizeMake((keys + 15) / 16, p.batch / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc setComputePipelineState:m->pipeline[REFINE_INDEX]];
    [enc setBuffer:m->indexNorms offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(p.batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (m->profile) m->stats.dispatches += 3;
    return true;
}

// The indexer is a separate operation for both sparse attention models.
// Qwen produces a block mask. Mistral emits a sorted list of positions.
static bool wm_encode_selector(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, int remaining,
                               wm_params p) {
    if (!(m->flags & WM_ATTN) || !m->pipeline[INDEX_TILE] || p.first || !p.stride) return false;
    bool tokens = op->kind == M_INDEX || op->kind == M_SELECT;
    if (tokens) p.indexed = WM_SELECTED_KEYS;
    unsigned int count = (p.position + p.batch) / (tokens ? 1 : 4);
    unsigned int kernel, gx, threads;
    if (op->kind == Q_INDEX_SCORE || op->kind == M_INDEX) {
        if (p.width != 128 || p.headsPerKV != 4 || p.yStep) return false;
        if (count <= p.stride) return true;
        if (remaining >= 2 && wm_matrix_index(m, enc, op, p)) return true;
        kernel = INDEX_TILE;
        gx = (count + 7) / 8;
        threads = 32;
    } else {
        if (count <= p.stride || m->pipeline[SELECT_RADIX].maxTotalThreadsPerThreadgroup < 256) return false;
        kernel = SELECT_RADIX;
        gx = 1;
        threads = 256;
    }
    [enc setComputePipelineState:m->pipeline[kernel]];
    [enc setBuffer:(id<MTLBuffer>)op->out offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)op->y offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(tokens ? op->weight : op->x) offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, p.batch, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    if (m->profile) m->stats.dispatches++;
    return true;
}

static MPSMatrix *wm_matrix(id<MTLBuffer> buf, NSUInteger rows, NSUInteger cols, MPSDataType type) {
    NSUInteger pitch = cols * (type == MPSDataTypeFloat32 ? 4 : 2);
    MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
        rowBytes:pitch dataType:type];
    return [[[MPSMatrix alloc] initWithBuffer:buf descriptor:desc] autorelease];
}

// Keep the GPU work in the caller's command buffer. Small projections and
// unsupported shapes use the same tiling and reduction paths as text.
static bool wm_image_mm(WMMetal *m, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc,
                        const wm_op *op, wm_params p) {
    if (!m->imageMM || p.batch < 96 || p.width%32 || p.groups%32 ||
        p.width < 128 || p.groups < 128 || p.xStep != p.width || p.outStep != p.groups || p.stride)
        return false;
    id<MTLBuffer> weights = op->weight;
    if (p.format == 1 || p.format == 4 || p.format == 8) {
        size_t bytes = (size_t)p.elements * 2;
        if (m->imageWeight.length < bytes) {
            id<MTLBuffer> next = [m->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!next) return false;
            [m->imageWeight release];
            m->imageWeight = next;
        }
        [enc setComputePipelineState:m->pipeline[IMAGE_UNPACK]];
        [enc setBuffer:m->imageWeight offset:0 atIndex:0];
        [enc setBuffer:weights offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((p.elements+511)/512,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        weights = m->imageWeight;
    } else if (p.format != 0 && p.format != 2) {
        return false;
    }
    [enc endEncoding];
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:m->device
        transposeLeft:NO transposeRight:YES resultRows:p.batch resultColumns:p.groups
        interiorColumns:p.width alpha:1 beta:0];
    [mm encodeToCommandBuffer:cb
        leftMatrix:wm_matrix(op->x,p.batch,p.width,MPSDataTypeFloat32)
        rightMatrix:wm_matrix(weights,p.groups,p.width,p.format ? MPSDataTypeFloat16 : MPSDataTypeFloat32)
        resultMatrix:wm_matrix(op->out,p.batch,p.groups,MPSDataTypeFloat32)];
    [mm release];
    return true;
}

// Only the dispatcher visits the graph. A specialized path binds the
// buffers it owns and reports how many consecutive operations it covers.
typedef struct {
    unsigned int kernel, gx, gy, gz, threads;
    void *out, *x, *y, *weight;
    size_t xOffset, outOffset;
} WMGrid;

static WMGrid wm_grid(const wm_op *op, wm_params p) {
    return (WMGrid){.kernel = op->kind,
                    .gx = wm_groups(op, p),
                    .gy = wm_rows(op, p),
                    .gz = 1,
                    .threads = 32,
                    .out = op->out,
                    .x = op->x,
                    .y = op->y,
                    .weight = op->weight};
}

static void wm_encode(WMMetal *m, id<MTLComputeCommandEncoder> enc, WMGrid g, wm_params p) {
    if (m->profile) m->stats.dispatches++;
    [enc setComputePipelineState:m->pipeline[g.kernel]];
    [enc setBuffer:(id<MTLBuffer>)g.out offset:g.outOffset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)g.x offset:g.xOffset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)g.y offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)g.weight offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(g.gx, g.gy, g.gz) threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
}

// Score, softmax and value mixing share a bounded pitch and must agree on
// the representation of the ranked blocks. Encode the triplet together.
static void wm_encode_blocks(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, wm_params p) {
    const wm_op *select = op - 1;
    wm_params sel = wm_batch(select, p.position, p.batch);
    WMGrid rank = wm_grid(select, sel);
    rank.kernel = RANK_BLOCKS;
    rank.gx = p.batch;
    rank.gy = 1;
    rank.out = select->x;
    rank.x = select->out;
    wm_encode(m, enc, rank, sel);

    unsigned int pitch = MIN(p.outStep, p.groups * WM_QWEN_COMPACT);
    bool decode = p.batch < 8;
    WMGrid score = wm_grid(op, p);
    score.weight = select->x;
    p.wStep = sel.xStep;
    p.outStep = pitch;
    if (decode) {
        score.kernel = SCORE_GQA;
        p.indexed = WM_COMPACT_BLOCKS;
        score.gx = WM_QWEN_COMPACT * (p.groups / 8);
    } else {
        score.kernel = SCORE_BLOCKS;
        score.gx = WM_QWEN_BUDGET / 32 + 1;
        score.gy = p.groups / 8;
        score.gz = p.batch;
    }
    wm_encode(m, enc, score, p);

    wm_params q = wm_batch(op + 1, p.position, p.batch);
    WMGrid norm = wm_grid(op + 1, q);
    q.xStep = q.outStep = pitch;
    q.wStep = op->params.wStep;
    norm.kernel = SOFTMAX_BLOCKS;
    norm.weight = op->weight;
    wm_encode(m, enc, norm, q);

    wm_params v = wm_batch(op + 2, p.position, p.batch);
    WMGrid mix = wm_grid(op + 2, v);
    v.xStep = pitch;
    v.indexed = WM_COMPACT_BLOCKS;
    v.wStep = decode ? sel.outStep : sel.xStep;
    mix.kernel = decode ? DECODE_GQA : MIX_BLOCKS;
    mix.weight = decode ? select->out : select->x;
    mix.gx /= decode ? 32 : 1024;
    wm_encode(m, enc, mix, v);
}

// Both whole batches and score-buffer slices use the same prompt layout.
static void wm_prompt_grid(WMMetal *m, WMGrid *g, wm_params p) {
    if (p.width != 128 || p.batch < 16 || p.verify || p.bidirectional || p.first) return;
    if (g->kernel == SOFTMAX && p.groups%16 == 0 && p.position+p.batch >= 512 &&
        m->pipeline[SOFTMAX_WIDE].maxTotalThreadsPerThreadgroup >= 512) {
        g->kernel = SOFTMAX_WIDE;
        g->threads = 512;
    } else if (g->kernel == MIX_GQA && p.headsPerKV == 16 && p.groups%2048 == 0 &&
               !p.kvBits && !p.indexed && p.stride%4 == 0) {
        g->kernel = MUSE_MIX_PROMPT;
    }
}

static void wm_score_tile(WMGrid *g, wm_params p) {
    unsigned int keys = p.position + p.batch;
    if (p.window) keys = MIN(keys, p.window + 31);
    g->kernel = SCORE_MM;
    g->gx = (keys + 31) / 32;
    g->gy = p.groups;
    g->gz = (p.batch + 31) / 32;
    g->threads = 128;
}

// Reuse the same score allocation for every slice of a long Muse prompt.
// Only the query input and final output advance through the batch.
static int wm_encode_slices(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, wm_params p,
                            size_t space, char *error) {
    unsigned int pitch = p.window ? MIN(p.outStep, p.groups * p.window) : p.outStep;
    unsigned int rows = (unsigned int)(space / pitch);
    if (rows >= 32) rows -= rows % 32;
    if (!rows) {
        snprintf(error, WM_ERROR_SIZE, "Metal score buffer cannot fit one query");
        return -1;
    }
    for (unsigned int first = 0; first < p.batch; first += rows) {
        unsigned int n = MIN(rows, p.batch - first);
        for (int k = 0; k < 3; k++) {
            wm_params q = wm_batch(op + k, p.position, p.batch);
            q.position += first;
            q.batch = n;
            if (k != 0) q.xStep = pitch;
            if (k != 2) q.outStep = pitch;
            WMGrid g = wm_grid(op + k, q);
            if (k == 0) {
                g.xOffset = (size_t)first * q.xStep * sizeof(float);
                wm_score_tile(&g, q);
            } else if (k == 2) {
                g.outOffset = (size_t)first * q.outStep * sizeof(float);
                g.kernel = MIX_GQA;
                g.gx /= 512;
            }
            wm_prompt_grid(m, &g, q);
            wm_encode(m, enc, g, q);
        }
    }
    return 3;
}

// Each selected Mistral position is a single key. The softmax still
// processes a contiguous row with at most p.window entries.
static void wm_individual_gqa(WMGrid *g, wm_params p, bool score) {
    if (p.width != 256 || p.headsPerKV != 16 || !p.window || p.slots || p.bidirectional || p.first ||
        p.groups % (score ? 16 : 4096))
        return;
    g->kernel = score ? M_SCORES : M_VALUES;
    g->gx /= score ? 8 : 32;
}

static bool wm_muse_gqa(WMGrid *g, wm_params p, bool score, bool tree) {
    if (p.width != 128 || p.headsPerKV != 16 || p.indexed || (p.kvBits && !tree) || p.bidirectional ||
        p.position < 64 || p.batch > WM_TREE_ROWS || (!p.verify && p.batch >= 16) || p.stride % 2 ||
        p.groups % (score ? 16 : 2048))
        return false;
    if (score) {
        unsigned int keys = p.position + p.batch;
        if (p.window) keys = MIN(keys, p.window);
        g->kernel = MUSE_SCORES;
        g->gx = (p.groups / 8) * ((keys + 7) / 8);
    } else {
        g->kernel = MUSE_VALUES;
        g->gx /= 128;
    }
    return true;
}

static void wm_mix_grid(WMGrid *g, const wm_op *op, int j, wm_params *p) {
    if (!p->indexed && p->batch < 8 && p->width == 256 && p->headsPerKV == 8 && !p->window && !p->slots &&
        !p->bidirectional && !p->kvBits && p->position >= 64) {
        g->kernel = DECODE_GQA;
        g->gx /= 32;
    } else if ((!p->kvBits || wm_packed_gqa(*p)) && p->width % 128 == 0 && p->headsPerKV % 4 == 0 &&
               (p->batch >= 8 || p->width == 128)) {
        g->kernel = MIX_GQA;
        g->gx /= 512;
        if (!p->window && !p->slots && !p->bidirectional && j >= 3 && op[-1].kind == SOFTMAX &&
            op[-2].kind == SCORE && op[-2].params.indexed == WM_BLOCK_MASK && op[-3].kind == Q_SELECT_BLOCKS &&
            op[-3].out == op[-2].weight && (p->position + p->batch) / 4 > op[-3].params.stride) {
            p->indexed = WM_BLOCK_MASK;
            p->wStep = op[-2].params.wStep;
            g->weight = op[-2].weight;
        }
    } else if (!p->verify && !p->bidirectional && p->width % 128 == 0 && p->batch >= 8) {
        g->kernel = MIX_VALUES;
        g->gx /= 128;
    }
}

static int wm_encode_attention(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, int j,
                               int remaining, wm_params p, bool tree, char *error) {
    bool score = op->kind == SCORE;
    if (score && remaining >= 3 && !tree) {
        if (p.batch >= WM_FUSED_MIN && wm_sliceable_attention(m, op)) {
            size_t space = [(id<MTLBuffer>)op->out length] / sizeof(float);
            if (space < (size_t)p.batch * p.outStep) return wm_encode_slices(m, enc, op, p, space, error);
        }
        if (j > 0 && m->pipeline[SCORE_BLOCKS] && p.position >= WM_QWEN_BUDGET &&
            (p.batch < 8 || (p.position >= 2 * WM_QWEN_BUDGET && p.batch >= 16 && !p.verify)) &&
            wm_qwen_triplet(op, 1)) {
            wm_encode_blocks(m, enc, op, p);
            return 3;
        }
    }
    WMGrid g = wm_grid(op, p);
    if (tree && !score && p.kvBits) {
        g.kernel = TREE_PACKED_MIX;
    } else if (p.indexed == WM_SELECTED_KEYS) {
        wm_individual_gqa(&g, p, score);
    } else if (!wm_muse_gqa(&g, p, score, tree)) {
        if (!score) {
            wm_mix_grid(&g, op, j, &p);
            wm_prompt_grid(m, &g, p);
        } else if (wm_packed_gqa(p) && p.groups % 8 == 0) {
            g.kernel = SCORE_GQA;
            g.gx /= 8;
        } else if (!p.verify && !p.bidirectional && m->pipeline[SCORE_MM] && !p.kvBits && p.width % 32 == 0 &&
                   p.batch >= 16) {
            wm_score_tile(&g, p);
        }
    }
    wm_encode(m, enc, g, p);
    return 1;
}

// Shader validation can increase the compiled tile's storage.
static bool wm_wide_tile(WMMetal *m, int kernel) {
    id<MTLComputePipelineState> tile = m->pipeline[kernel];
    return tile.maxTotalThreadsPerThreadgroup >= 256 &&
           tile.staticThreadgroupMemoryLength <= m->device.maxThreadgroupMemoryLength;
}

// The wider kernel shares rounded input rows across many 64-row tiles.
// Fall back to in-tile conversion if the device can't fit the workspace.
static void wm_prepare_half(WMMetal *m, id<MTLComputeCommandEncoder> enc, WMGrid *g, wm_params p) {
    int kernel = p.format == WM_NVFP4 ? PROJECT_NVFP4 : PROJECT_FRACTIONAL;
    if (p.stride || p.groups < 4096 || p.batch%128 ||
        p.width%64 || p.xStep != p.width || !wm_wide_tile(m, kernel)) return;
    size_t elements = (size_t)p.batch*p.width;
    if (m->halfInput.length < elements*2) {
        id<MTLBuffer> next = [m->device newBufferWithLength:elements*2 options:MTLResourceStorageModePrivate];
        if (!next) return;
        [m->halfInput release];
        m->halfInput = next;
    }
    [enc setComputePipelineState:m->pipeline[HALF_INPUT]];
    [enc setBuffer:m->halfInput offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)g->x offset:g->xOffset atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(elements/(4*128),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if (m->profile) m->stats.dispatches++;
    g->kernel = kernel;
    g->x = m->halfInput;
    g->gy = p.batch / 128;
    g->threads = 256;
}

static bool wm_muse_projection(const wm_op *op, wm_params p, unsigned int width, unsigned int rows) {
    return op->kind == PROJECT && op->groups == rows && op->params.width == width &&
           op->params.xStep == width && op->params.outStep == rows && op->params.format == p.format &&
           op->params.kvBits == p.kvBits && op->params.elements == p.elements;
}

// In the Muse MLP only the down projection consumes the gated rows.
// Keep its FP16 input in the gate scratch until that projection runs.
static bool wm_muse_mlp(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op,
                        int remaining, WMGrid g, wm_params p) {
    if (remaining < 4 || (g.kernel != PROJECT_FRACTIONAL && g.kernel != PROJECT_NVFP4) ||
        p.width < 4096 || p.outStep != p.groups || op->out == op->x) return false;
    const wm_op *up = op+1, *gate = op+2, *down = op+3;
    if (!wm_muse_projection(up, p, p.width, p.groups) || up->x != op->x || up->out == op->out ||
        gate->kind != GATE || gate->x != op->out || gate->y != up->out || gate->out != op->out ||
        gate->params.width != p.groups || gate->params.xStep != p.groups ||
        gate->params.yStep != p.groups || gate->params.outStep != p.groups ||
        !wm_muse_projection(down, p, p.groups, p.width) || down->x != gate->out || down->out == gate->out)
        return false;
    for (int j = 0; j < 4; j++) {
        wm_params q = op[j].params;
        if (op[j].output || op[j].minPosition || q.verify || q.stride || q.streams > 1 || q.iteration) return false;
    }
    int kernel = p.format == WM_NVFP4 ? GATE_NVFP4 : GATE_FRACTIONAL;
    if (!wm_wide_tile(m, kernel)) return false;
    wm_params q = wm_batch(down, p.position, p.batch);
    WMGrid next = wm_grid(down, q);
    next.kernel = g.kernel;
    next.x = g.out;
    next.gx = q.groups / 64;
    next.gy = g.gy;
    next.threads = g.threads;

    g.kernel = kernel;
    g.gx *= 2;
    g.y = up->weight;
    wm_encode(m, enc, g, p);
    wm_encode(m, enc, next, q);
    if (m->profile) m->stats.tiled += 2;
    return true;
}

static int wm_encode_projection(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, int remaining,
                                wm_params p) {
    WMGrid g = wm_grid(op, p);
    int consumed = 1;
    if (m->pipeline[PROJECT_FRAGMENT] && p.groups % 16 == 0 && p.width % 32 == 0 && p.xStep % 4 == 0 &&
        p.batch <= 16 &&
        ((p.format == WM_FRACTIONAL && (p.verify || p.batch >= 4)) ||
         (p.format == WM_NVFP4 && (p.verify || p.batch >= 2)))) {
        // Verified branches keep the same reduction even on a short tail.
        g.kernel = PROJECT_FRAGMENT;
        g.gx /= 16;
        g.gy = 1;
        if (m->profile) m->stats.tiled++;
    } else if (m->pipeline[PROJECT_MM] && p.batch >= 8 && p.width % 32 == 0 && p.groups % 32 == 0 &&
               p.xStep % 4 == 0) {
        bool half = p.batch >= 48 && !p.verify && (!p.kvBits || p.kvBits == 32) && p.groups % 64 == 0 &&
                    p.groups >= 512 && (p.format == WM_NVFP4 || p.format == WM_FRACTIONAL);
        bool small = p.batch <= 32 || (p.format == 1 && p.groups <= 256);
        g.kernel = small ? PROJECT_SMALL : half ? PROJECT_HALF : PROJECT_MM;
        g.gx = p.groups / (half ? 64 : 32);
        g.gy = small ? (p.batch + 31) / 32 : (p.batch + 63) / 64;
        g.threads = 128;
        if (p.format == 4 && !p.verify && p.batch >= 64 && wm_project_streams(op, remaining)) {
            g.kernel = PROJECT_STREAMS;
            g.y = op[1].x;
            g.out = op[1].out;
            consumed = 2;
        } else if (half) {
            wm_prepare_half(m, enc, &g, p);
            if (wm_muse_mlp(m, enc, op, remaining, g, p)) return 4;
        }
        if (m->profile) m->stats.tiled++;
    } else if ((m->flags & WM_WIDE) && p.format == 1 && p.width % 4 == 0 && !p.stride && p.batch < 8 &&
               m->pipeline[WIDE_BF16].maxTotalThreadsPerThreadgroup >= 128) {
        g.kernel = WIDE_BF16;
        g.threads = 128;
    } else if ((m->flags & WM_MULTIROW) && p.batch < 8 && p.groups % 4 == 0 &&
               (p.format == 4 || p.format == WM_FRACTIONAL || (p.format == WM_NVFP4 && p.width % 16 == 0))) {
        g.kernel = PROJECT4;
        g.gx /= 4;
        if (remaining >= 2 && op[1].kind == Q_MIX_STREAMS && op[1].y == op->out && op[1].params.stride == 4 &&
            op[1].params.width == g.gx) {
            g.kernel = PROJECT_MIX4;
            g.y = op[1].x;
            g.out = op[1].out;
            consumed = 2;
        } else if (p.batch >= 2 && p.batch <= 4 && p.format != WM_NVFP4 && p.xStep % 4 == 0) {
            g.kernel = PROJECT_BLOCK2 + p.batch - 2;
            g.gy = 1;
        }
    }
    wm_encode(m, enc, g, p);
    return consumed;
}

static int wm_encode_op(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, int j, int remaining,
                        wm_params p, bool tree, char *error) {
    WMGrid g = wm_grid(op, p);
    int consumed = 1;
    switch (op->kind) {
    case PROJECT:
        return wm_encode_projection(m, enc, op, remaining, p);
    case Q_INDEX_SCORE:
    case Q_SELECT_BLOCKS:
    case M_INDEX:
    case M_SELECT:
        if (wm_encode_selector(m, enc, op, remaining, p)) return 1;
        break;
    case SCORE:
    case MIX:
        if (m->flags & WM_ATTN) return wm_encode_attention(m, enc, op, j, remaining, p, tree, error);
        break;
    case SOFTMAX:
        if (tree) g.kernel = TREE_SOFTMAX;
        else wm_prompt_grid(m, &g, p);
        break;
    case Q_ROPE4:
        if (tree) g.kernel = TREE_ROPE;
        break;
    case Q_EXPERT_IN:
        if (m->grouped && p.batch >= 8 && remaining >= 2 && op[1].kind == Q_EXPERT_OUT &&
            op[1].params.format == p.format &&
            (p.format == 1 || p.format == 4 || p.format == 8 || p.format == WM_MXFP4) &&
            wm_grouped_experts(m, enc, op, p.position, p.batch))
            return 2;
        if ((m->flags & WM_MULTIROW) && p.batch < 8 && (p.format == 4 || p.format == WM_FRACTIONAL) &&
            p.stride % 2 == 0) {
            g.kernel = EXPERT_IN4;
            g.gx /= 2;
        }
        break;
    case Q_INJECT:
        if (!wm_inject_norm(op, remaining)) break;
        p.eps = op[1].params.eps;
        if ((m->flags & WM_RESIDUAL) && p.width % 4 == 0 && p.width <= 2048 &&
            m->pipeline[RESIDUAL_NORM].maxTotalThreadsPerThreadgroup >= 256 && wm_next_gate(op, remaining)) {
            g.kernel = RESIDUAL_NORM;
            g.gx = p.batch;
            g.gy = 1;
            g.threads = 256;
            g.weight = op[1].y;
            [enc setBuffer:(id<MTLBuffer>)op[1].out offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)op[2].weight offset:0 atIndex:7];
            consumed = 3;
        } else if (p.width == 2048 && p.batch >= 8 && !p.verify &&
                   m->pipeline[INJECT_RMS].maxTotalThreadsPerThreadgroup >= 512) {
            g.kernel = INJECT_RMS;
            g.threads = 512;
            g.weight = op[1].y;
            [enc setBuffer:(id<MTLBuffer>)op[1].out offset:0 atIndex:6];
            consumed = 2;
        }
        break;
    case Q_RMS:
        if (!p.queryScale && (p.width == 2048 || p.width == 3072 || p.width == 6656) &&
            m->pipeline[RMS_WIDE].maxTotalThreadsPerThreadgroup >= 512 &&
            m->device.maxThreadgroupMemoryLength >= (p.width + 4) * sizeof(float)) {
            g.kernel = RMS_WIDE;
            g.threads = 512;
            [enc setThreadgroupMemoryLength:(p.width + 4) * sizeof(float) atIndex:0];
        }
        break;
    case IMAGE_ATTENTION:
        if (m->pipeline[IMAGE_TILE] && p.width == 128) {
            g.kernel = IMAGE_TILE;
            g.gx = (p.elements+7) / 8;
            g.gy = p.slots;
        }
        break;
    case Q_CONV: {
        unsigned int tiles = wm_conv_tiles(op, p);
        if ((m->flags & WM_ATTN) && tiles) {
            g.kernel = CONV8;
            g.gx = (p.width + 127) / 128;
            g.gy = tiles;
            g.threads = 128;
        }
        break;
    }
    case M_GDP:
        if ((m->flags & WM_ATTN) && !p.undo && !p.verify && p.batch >= 32 && p.width == 128 &&
            p.stride == 64 && p.headsPerKV == 3 && p.groups % 64 == 0) {
            g.kernel = M_GDP_PAIR;
            g.gx /= 2;
        }
        break;
    case Q_DELTA:
        if ((m->flags & WM_ATTN) && p.width == 128) {
            bool pair = p.batch >= 32 && p.groups % 128 == 0;
            g.kernel = pair ? DELTA_PAIR : DELTA128;
            if (pair) g.gx /= 2;
        }
        break;
    default:
        break;
    }
    wm_encode(m, enc, g, p);
    return consumed;
}

static int wm_dispatch(void *device, const wm_tree *tree, const wm_op *ops, int count, const int *ids, int n, int pos,
                       float *logits, size_t bytes, char *error) {
    @autoreleasepool {
        WMMetal *m = device;
        uint64_t start = m->profile ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        // The vision encoder borrows the text device. Drop its unpack
        // workspace when prefill resumes instead of retaining it for decode.
        if (ids && m->imageWeight) {
            [m->imageWeight release];
            m->imageWeight = nil;
        }
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            snprintf(error, WM_ERROR_SIZE, "could not start Metal command buffer");
            return -1;
        }
        if (ids) [enc setBytes:ids length:n*sizeof(*ids) atIndex:5];
        static const wm_tree linear = {0};
        if (n <= WM_TREE_ROWS) [enc setBytes:tree ? tree : &linear length:sizeof(wm_tree) atIndex:8];
        for (int j = 0; j < count;) {
            const wm_op *op = ops+j;
            if (op->output && !logits) break;
            if ((unsigned int)(pos+n) <= op->minPosition) {
                j++;
                continue;
            }
            wm_params p = wm_batch(op,pos,n);
            if (!ids && op->kind == PROJECT && wm_image_mm(m,cb,enc,op,p)) {
                if (m->profile) m->stats.tiled++;
                enc = [cb computeCommandEncoder];
                j++;
                continue;
            }
            int consumed = wm_encode_op(m,enc,op,j,count-j,p,tree != NULL,error);
            if (consumed < 0) {
                [enc endEncoding];
                return -1;
            }
            j += consumed;
        }
        [enc endEncoding];
        if (m->profile) m->stats.encode_seconds += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) * 1e-9;
        [cb commit];
        [cb waitUntilCompleted];
        wm_finish_prefetch(m);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(error, WM_ERROR_SIZE, "Metal execution failed: %s", cb.error.localizedDescription.UTF8String);
            return -1;
        }
        if (m->profile) {
            m->stats.buffers++;
            double elapsed = cb.GPUEndTime - cb.GPUStartTime;
            if (elapsed > 0 && cb.GPUStartTime > 0) {
                m->stats.gpu_seconds += elapsed;
                m->stats.timed++;
            }
        }
        if (logits) memcpy(logits, [(id<MTLBuffer>)ops[count-1].out contents], bytes);
        return 0;
    }
}

int wm_run(void *device, const wm_op *ops, int count, const int *ids, int n, int pos,
           float *logits, size_t bytes, char *error) {
    return wm_dispatch(device,NULL,ops,count,ids,n,pos,logits,bytes,error);
}

int wm_verify_tree(void *device, const wm_op *ops, int count, const int *ids, int n, int pos,
                   const unsigned char *parent, float *logits, size_t bytes, char *error) {
    WMMetal *m = device;
    wm_tree tree = {0};
    if (!(m->flags & WM_ATTN) || pos<64 || count<1 || !ops[0].params.verify || !wm_build_tree(&tree,parent,n)) {
        snprintf(error,WM_ERROR_SIZE,"invalid Metal tree verification request");
        return -1;
    }
    return wm_dispatch(device,&tree,ops,count,ids,n,pos,logits,bytes,error);
}

int wm_keep_path(void *device, const wm_op *ops, int count, int pos, const unsigned char *path, int n) {
    if (!wm_valid_path(path,n)) return -1;
    // Verification has completed. The shared KV buffers are CPU visible,
    // so retaining a few rows needs no additional GPU command buffer.
    for (int j=0;j<count;j++) {
        wm_params p=ops[j].params;
        p.stride=wm_kv_stride(ops+j);
        if (!p.stride) continue;
        float *data=wm_contents(ops[j].out);
        for (int i=1;i<n;i++) {
            if (path[i]==i) continue;
            size_t from=pos+path[i], to=pos+i;
            if (p.slots) {
                from%=p.slots;
                to%=p.slots;
            }
            memcpy(data+to*p.stride,data+from*p.stride,p.stride*sizeof(float));
        }
    }
    return 0;
}
