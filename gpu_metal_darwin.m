//go:build !kerneltest && cgo

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <dispatch/dispatch.h>

#include "native/gpu.h"
#include <time.h>
#include <unistd.h>

enum { GROUP_SLOTS = KERNEL_COUNT, GROUP_PROJECT, GROUP_REDUCE, PROJECT_MM, PROJECT_HALF, HALF_INPUT, PROJECT_FRACTIONAL, COMPACT_ROUTES, EXPERT_MM, SCORE_MM,
       INDEX_TILE, SELECT_RADIX, RANK_BLOCKS, SCORE_BLOCKS, SOFTMAX_BLOCKS, IMAGE_UNPACK, IMAGE_TILE, PROJECT_FRAGMENT, MIX_GQA, CONV8,
       PROJECT4, PROJECT_BLOCK2, PROJECT_BLOCK3, PROJECT_BLOCK4, EXPERT_IN4, PROJECT_MIX4, DELTA128, MIX_VALUES, SCORE_GQA, DECODE_GQA,
       MUSE_SCORES, MUSE_VALUES, TREE_ROPE, TREE_SOFTMAX, TREE_PACKED_MIX, RMS_WIDE, RESIDUAL_NORM, WIDE_BF16, METAL_COUNT };

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[METAL_COUNT];
    id<MTLBuffer> links, parts, halfInput, imageWeight;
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
            @"wm_image_pack",
            @"wm_group_slots", @"wm_group_project", @"wm_group_reduce", @"wm_project_mm", @"wm_project_half",
            @"wm_half_input", @"wm_project_fractional", @"wm_compact_routes", @"wm_expert_mm",
            @"wm_score_mm", @"wm_index_tile", @"wm_select_radix", @"wm_rank_blocks", @"wm_score_blocks",
            @"wm_softmax_blocks", @"wm_image_unpack", @"wm_image_tile", @"wm_project_fragment", @"wm_mix_gqa", @"wm_conv8",
            @"wm_project4", @"wm_project_block2", @"wm_project_block3", @"wm_project_block4", @"wm_expert_in4", @"wm_project_mix4", @"wm_delta128", @"wm_mix_values", @"wm_score_gqa", @"wm_decode_gqa",
            @"wm_muse_scores", @"wm_muse_values", @"wm_tree_rope", @"wm_tree_softmax", @"wm_tree_packed_mix",
            @"wm_rms_wide", @"wm_residual_norm", @"wm_wide_bf16"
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

int wm_write(void *buffer, const float *data, size_t bytes) {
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

    [enc setComputePipelineState:m->pipeline[mm ? EXPERT_MM : GROUP_PROJECT]];
    [enc setBuffer:(id<MTLBuffer>)op->out offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)op->weight offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(mm ? p.stride/32 : p.stride, mm ? tiles : slots, 1) threadsPerThreadgroup:threads];

    ++op;
    p = wm_batch(op, pos, n);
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

// Match only a residual update followed immediately by normalization
// and a four-row projection back into the same gate buffer.
static bool wm_can_fuse_residual(const wm_op *op) {
    const wm_op *norm = op+1, *gate = op+2;
    return op->groups == 4 && op->params.width % 4 == 0 && op->params.width <= 2048 &&
           norm->kind == Q_RMS && norm->x == op->out && norm->groups == 4 &&
           norm->params.width == op->params.width && gate->kind == PROJECT &&
           gate->params.format == 1 && gate->params.width == op->params.width*4 &&
           gate->groups == 4 && gate->x == norm->out && gate->out == op->y;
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

// The wider kernel shares rounded input rows across many 64-row tiles.
// Fall back to in-tile conversion if the device can't fit the workspace.
static bool wm_prepare_half(WMMetal *m, id<MTLComputeCommandEncoder> enc, const wm_op *op, wm_params p) {
    if (p.format != WM_FRACTIONAL || p.stride || p.groups < 4096 || p.batch%128 ||
        p.width%64 || p.xStep != p.width ||
        m->pipeline[PROJECT_FRACTIONAL].maxTotalThreadsPerThreadgroup < 256) return false;
    size_t elements = (size_t)p.batch*p.width;
    if (m->halfInput.length < elements*2) {
        id<MTLBuffer> next = [m->device newBufferWithLength:elements*2 options:MTLResourceStorageModePrivate];
        if (!next) return false;
        [m->halfInput release];
        m->halfInput = next;
    }
    [enc setComputePipelineState:m->pipeline[HALF_INPUT]];
    [enc setBuffer:m->halfInput offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)op->x offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(elements/(4*128),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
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
        unsigned int pitch = 0;
        int compact = -3; // index of a score op followed by softmax and mix
        int slice = -1;
        unsigned int first = 0, rows = 0, slicePitch = 0;
        for (int j = 0; j < count; j++) {
            const wm_op *op = ops + j;
            if (op->output && !logits) break;
            wm_params p = wm_batch(op, pos, n);
            if (!ids && op->kind == PROJECT && wm_image_mm(m,cb,enc,op,p)) {
                if (m->profile) m->stats.tiled++;
                enc = [cb computeCommandEncoder];
                continue;
            }
            if (slice < 0 && op->kind == SCORE && n >= WM_FUSED_MIN && j+2 < count &&
                wm_sliceable_attention(m, op)) {
                size_t space = [(id<MTLBuffer>)op->out length] / sizeof(float);
                if (space < (size_t)n*p.outStep) {
                    slice = j;
                    first = 0;
                    slicePitch = p.window ? MIN(p.outStep, p.groups*p.window) : p.outStep;
                    rows = (unsigned int)(space / slicePitch);
                    // Keep full score tiles except for the last slice.
                    if (rows >= 32) rows -= rows%32;
                    if (!rows) {
                        snprintf(error, WM_ERROR_SIZE, "Metal score buffer cannot fit one query");
                        return -1;
                    }
                }
            }
            size_t xOffset = 0, outOffset = 0;
            if (slice >= 0) {
                p.position += first;
                p.batch = MIN((unsigned int)n-first, rows);
                if (j != slice) p.xStep = slicePitch;
                if (j != slice+2) p.outStep = slicePitch;
                if (j == slice) xOffset = (size_t)first*p.xStep*sizeof(float);
                if (j == slice+2) outOffset = (size_t)first*p.outStep*sizeof(float);
            }
            if (m->grouped && n >= 8 && op->kind == Q_EXPERT_IN &&
                (p.format == 1 || p.format == 4 || p.format == 8 || p.format == WM_MXFP4) &&
                j+1 < count && op[1].kind == Q_EXPERT_OUT && op[1].params.format == p.format &&
                wm_grouped_experts(m, enc, op, pos, n)) {
                j++;
                continue;
            }
            int kernel = op->kind;
            unsigned int gx = wm_groups(op, pos+n-1), gy = wm_rows(op,p);
            unsigned int threads = 32, gz = 1;
            void *out = op->out, *y = op->y, *weight = op->weight;
            if (tree && op->kind == Q_ROPE4) {
                kernel = TREE_ROPE;
            } else if (tree && op->kind == SOFTMAX) {
                kernel = TREE_SOFTMAX;
            } else if (tree && op->kind == MIX && p.kvBits) {
                kernel = TREE_PACKED_MIX;
            } else if ((m->flags & WM_ATTN) && op->kind == Q_INDEX_SCORE && gx > 1 && m->pipeline[INDEX_TILE] &&
                       p.width == 128 && p.headsPerKV == 4 && !p.yStep && !p.first) {
                kernel = INDEX_TILE;
                gx = (gx+7)/8;
            } else if ((m->flags & WM_ATTN) && op->kind == Q_SELECT_BLOCKS && !p.first &&
                       p.stride && (p.position+p.batch)/4 > p.stride &&
                       m->pipeline[SELECT_RADIX].maxTotalThreadsPerThreadgroup >= 256) {
                kernel = SELECT_RADIX;
                threads = 256;
            } else if ((m->flags & WM_ATTN) && op->kind == SCORE && m->pipeline[SCORE_BLOCKS] &&
                p.position >= WM_QWEN_BUDGET && j > 0 && j+2 < count && wm_qwen_triplet(op,1) &&
                (p.batch < 8 || (p.position >= 2*WM_QWEN_BUDGET && p.batch >= 16 && !p.verify))) {
                pitch = p.groups*WM_QWEN_COMPACT;
                if (p.outStep < pitch) pitch = p.outStep;
                p.outStep = pitch;
                const wm_op *select = op-1;
                wm_params sel = wm_batch(select,pos,n);
                [enc setComputePipelineState:m->pipeline[RANK_BLOCKS]];
                [enc setBuffer:(id<MTLBuffer>)select->x offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)select->out offset:0 atIndex:1];
                [enc setBytes:&sel length:sizeof sel atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                if (m->profile) m->stats.dispatches++;
                compact = j;
                if (p.batch < 8) {
                    kernel = SCORE_GQA;
                    p.indexed = WM_COMPACT_BLOCKS;
                    gx = WM_QWEN_COMPACT*(p.groups/8);
                } else {
                    kernel = SCORE_BLOCKS;
                    gx = WM_QWEN_BUDGET/32+1;
                    gy = p.groups/8;
                    gz = p.batch;
                }
                weight = select->x;
                p.wStep = sel.xStep;
            } else if (j == compact+1) {
                p.xStep = p.outStep = pitch;
                kernel = SOFTMAX_BLOCKS;
                weight = op[-1].weight;
                p.wStep = op[-1].params.wStep;
            } else if (j == compact+2) {
                p.xStep = pitch;
                p.indexed = WM_COMPACT_BLOCKS;
                if (p.batch < 8) {
                    kernel = DECODE_GQA;
                    gx /= 32;
                    weight = op[-3].out;
                    p.wStep = op[-3].params.outStep;
                } else {
                    kernel = MIX_GQA;
                    gx /= 512;
                    weight = op[-3].x;
                    p.wStep = op[-3].params.xStep;
                }
            } else if ((m->flags & WM_ATTN) && op->kind == MIX && !p.indexed &&
                       p.batch < 8 && p.width == 256 && p.headsPerKV == 8 && !p.window &&
                       !p.slots && !p.bidirectional && !p.kvBits && p.position >= 64) {
                kernel = DECODE_GQA;
                gx /= 32;
            } else if ((m->flags & WM_RESIDUAL) && op->kind == Q_INJECT && j+2 < count &&
                m->pipeline[RESIDUAL_NORM].maxTotalThreadsPerThreadgroup >= 256 &&
                wm_can_fuse_residual(op)) {
                kernel = RESIDUAL_NORM;
                gx = n;
                gy = 1;
                threads = 256;
                weight = op[1].y;
                [enc setBuffer:(id<MTLBuffer>)op[1].out offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)op[2].weight offset:0 atIndex:7];
                j += 2;
            } else if (op->kind == Q_RMS && (p.width == 2048 || p.width == 3072 || p.width == 6656) &&
                       m->pipeline[RMS_WIDE].maxTotalThreadsPerThreadgroup >= 512 &&
                       m->device.maxThreadgroupMemoryLength >= (p.width+4)*sizeof(float)) {
                kernel = RMS_WIDE;
                threads = 512;
                [enc setThreadgroupMemoryLength:(p.width+4)*sizeof(float) atIndex:0];
            } else if (op->kind == IMAGE_ATTENTION && m->pipeline[IMAGE_TILE] &&
                       p.state && p.width == 128 && p.headsPerKV == 1 && p.elements%8 == 0) {
                kernel = IMAGE_TILE;
                gx = p.elements/8;
                gy = p.slots;
            } else if (op->kind == PROJECT && m->pipeline[PROJECT_FRAGMENT] &&
                       p.groups % 16 == 0 && p.width % 32 == 0 && p.xStep % 4 == 0 &&
                       p.batch <= 16 && ((p.format == WM_FRACTIONAL && (p.verify || p.batch >= 4)) ||
                                         (p.format == WM_NVFP4 && (p.verify || p.batch >= 2)))) {
                // A short verified branch must use the same accumulation
                // order as its row in a wider verification.
                kernel = PROJECT_FRAGMENT;
                gx /= 16;
                gy = 1;
                if (m->profile) m->stats.tiled++;
            } else if (m->pipeline[PROJECT_MM] && op->kind == PROJECT && p.batch >= 8 &&
                p.width % 32 == 0 && op->groups % 32 == 0 && p.xStep % 4 == 0) {
                bool half = p.batch >= 48 && !p.verify && (!p.kvBits || p.kvBits == 32) && p.groups % 64 == 0 &&
                            p.groups >= 512 && (p.format == WM_NVFP4 || p.format == WM_FRACTIONAL);
                kernel = half ? PROJECT_HALF : PROJECT_MM;
                gx = op->groups/(half ? 64 : 32);
                gy = (p.batch+63)/64;
                threads = 128;
                if (half && wm_prepare_half(m,enc,op,p)) {
                    kernel = PROJECT_FRACTIONAL;
                    gy = p.batch/128;
                    threads = 256;
                }
                if (m->profile) m->stats.tiled++;
            } else if ((m->flags & WM_WIDE) && op->kind == PROJECT && p.format == 1 &&
                       p.width % 4 == 0 && !p.stride && p.batch < 8 &&
                       m->pipeline[WIDE_BF16].maxTotalThreadsPerThreadgroup >= 128) {
                kernel = WIDE_BF16;
                threads = 128;
            } else if ((m->flags & WM_MULTIROW) && p.batch < 8 &&
                       (p.format == 4 || p.format == WM_FRACTIONAL ||
                        (op->kind == PROJECT && p.format == WM_NVFP4 && p.width % 16 == 0))) {
                if (op->kind == PROJECT && p.groups % 4 == 0) {
                    kernel = PROJECT4;
                    gx /= 4;
                    if (j+1 < count && op[1].kind == Q_MIX_STREAMS && op[1].y == op->out &&
                        op[1].params.stride == 4 && op[1].params.width == gx) {
                        kernel = PROJECT_MIX4;
                        y = op[1].x;
                        out = op[1].out;
                        j++;
                    } else if (p.batch >= 2 && p.batch <= 4 && p.format != WM_NVFP4 && p.xStep % 4 == 0) {
                        kernel = PROJECT_BLOCK2 + p.batch - 2;
                        gy = 1;
                    }
                } else if (op->kind == Q_EXPERT_IN && p.stride % 2 == 0) {
                    kernel = EXPERT_IN4;
                    gx /= 2;
                }
            } else if ((m->flags & WM_ATTN) && op->kind == Q_CONV && p.stride == 1 && n >= 8) {
                kernel = CONV8;
                gx = (p.width+127)/128;
                gy = (n+7)/8;
                threads = 128;
            } else if ((m->flags & WM_ATTN) && (op->kind == SCORE || op->kind == MIX) &&
                       p.width == 128 && p.headsPerKV == 16 && !p.indexed && (!p.kvBits || tree) &&
                       !p.bidirectional && slice < 0 && p.position >= 64 && n <= WM_TREE_ROWS && (p.verify || p.batch < 16) &&
                       p.stride % 2 == 0 && p.groups % (op->kind == SCORE ? 16 : 2048) == 0) {
                if (op->kind == SCORE) {
                    unsigned int keys = p.position+p.batch;
                    if (p.window) keys = MIN(keys, p.window);
                    kernel = MUSE_SCORES;
                    gx = (p.groups/8)*((keys+7)/8);
                } else {
                    kernel = MUSE_VALUES;
                    gx /= 128;
                }
            } else if ((m->flags & WM_ATTN) && op->kind == SCORE && wm_packed_gqa(p) && p.groups % 8 == 0) {
                kernel = SCORE_GQA;
                gx /= 8;
            } else if ((m->flags & WM_ATTN) && op->kind == SCORE && p.indexed != WM_SELECTED_KEYS && !p.verify && !p.bidirectional && m->pipeline[SCORE_MM] &&
                       !p.kvBits && p.width % 32 == 0 && (p.batch >= 16 || slice >= 0)) {
                kernel = SCORE_MM;
                unsigned int keys = p.position+p.batch;
                if (p.window) keys = MIN(keys, p.window+31);
                gx = (keys+31)/32;
                gy = p.groups;
                gz = (p.batch+31)/32;
                threads = 128;
            } else if ((m->flags & WM_ATTN) && op->kind == MIX && p.indexed != WM_SELECTED_KEYS && (!p.kvBits || wm_packed_gqa(p)) &&
                       p.width % 128 == 0 && p.headsPerKV % 4 == 0 && (p.batch >= 8 || p.width==128)) {
                kernel = MIX_GQA;
                gx /= 512;
                if (!p.window && !p.slots && !p.bidirectional && j >= 3 &&
                    op[-1].kind == SOFTMAX && op[-2].kind == SCORE && op[-2].params.indexed == WM_BLOCK_MASK &&
                    op[-3].kind == Q_SELECT_BLOCKS && op[-3].out == op[-2].weight &&
                    (p.position+p.batch)/4 > op[-3].params.stride) {
                    p.indexed = WM_BLOCK_MASK;
                    p.wStep = op[-2].params.wStep;
                    weight = op[-2].weight;
                }
            } else if ((m->flags & WM_ATTN) && op->kind == Q_DELTA && p.width == 128) {
                kernel = DELTA128;
            } else if ((m->flags & WM_ATTN) && op->kind == MIX && p.indexed != WM_SELECTED_KEYS && !p.verify && !p.bidirectional && p.width % 128 == 0 && p.batch >= 8) {
                kernel = MIX_VALUES;
                gx /= 128;
            }
            if (m->profile) m->stats.dispatches++;
            [enc setComputePipelineState:m->pipeline[kernel]];
            [enc setBuffer:(id<MTLBuffer>)out offset:outOffset atIndex:0];
            [enc setBuffer:kernel == PROJECT_FRACTIONAL ? m->halfInput : (id<MTLBuffer>)op->x offset:xOffset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)weight offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            if (slice >= 0 && j == slice+2) {
                first += p.batch;
                if (first < (unsigned int)n) j = slice-1;
                else slice = -1;
            }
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
