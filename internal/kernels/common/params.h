// Shared by token storage, expert routing and the Go batch limit.
#define WM_CUDA_MAX_BATCH 2048
#define WM_MXFP4 5
#define WM_NVFP4 6
#define WM_EXPERT_NVFP4 7
#define WM_MXFP8 9
#define WM_ROUTED_NVFP4 10
#define WM_FRACTIONAL 3
#define WM_BLOCK_MASK 1
#define WM_SELECTED_KEYS 2
#define WM_COMPACT_BLOCKS 3
// Full groups selected by the optimized Qwen attention kernels.
#define WM_QWEN_BUDGET 2048u
// The current four-token group can also contain up to three unpooled keys.
#define WM_QWEN_COMPACT (WM_QWEN_BUDGET+3u)
// Shared layout for the Go command list and both device compilers.
typedef struct {
    unsigned int width, format, elements, stride, headsPerKV;
    unsigned int indexed, position, token;
    // Token pitches are in elements. Weights and persistent caches have
    // pitch zero. Recurrent buffers keep their state after the output rows.
    unsigned int outStep, xStep, yStep, wStep, state;
    unsigned int batch, first, groups, window, slots, kvBits, calibrated, undo, origin, bidirectional, verify, streams, iteration;
    unsigned int q4Group64; // one BF16 scale and offset per 64 INT4 values when set
    unsigned int mrope; // Qwen temporal, height and width positions in the weight slot
    unsigned int gelu; // tanh GELU for shared and grouped expert kernels
    float eps, theta, queryScale;
#if !defined(__APPLE__) && !defined(__METAL_VERSION__)
    // CUDA graph nodes have fixed arguments. Read the current token and
    // position from the stream's staging buffer only during graph replay.
    const int *decode;
#endif
} wm_params;

// Verification lays candidates out in topological order. RoPE and the
// causal window use each node's depth. Key/value writes use the node's
// physical row so that siblings never overwrite each other.
#define WM_TREE_ROWS 16
typedef struct {
    unsigned int count;
    unsigned char depth[WM_TREE_ROWS], path[WM_TREE_ROWS][WM_TREE_ROWS];
} wm_tree;

// Sampling uses one warp per tile. Each pass keeps k entries per 256
// candidates, so even the widest shortlist shrinks by at least half.
#define WM_SAMPLE_WIDTH 256u
#define WM_SAMPLE_K 128u
typedef struct {
    unsigned int count, k, previous, reset;
    float scale, cap, penalty, temperature, topP, minP, uniform, remainder;
} wm_sampling;
typedef struct {
    unsigned int rank, id;
} wm_choice;
