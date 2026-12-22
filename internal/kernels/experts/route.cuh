// A slot is one token and one of its selected experts. Compact all slots
// for an expert into 16-row tiles without moving any activation data.
struct wm_tile { uint expert, span, slots[16]; };

__global__ void wm_experts_route_tiles(uint *used, wm_tile *tiles, const float *choices, uint slots) {
    __shared__ uint matches[WM_CUDA_MAX_BATCH]; // at most one slot per token per expert
    uint lane=threadIdx.x, count=0;
    for (uint base=0;base<slots;base+=32) {
        uint slot=base+lane;
        bool hit=slot<slots && uint(choices[2*slot])==blockIdx.x;
        uint ballot=__ballot_sync(0xffffffff,hit);
        if (hit) matches[count+__popc(ballot&((1u<<lane)-1))]=slot;
        count+=__popc(ballot);
    }
    if (!count) return;
    __syncwarp();
    uint first=0;
    if (!lane) first=atomicAdd(used,(count+15)/16);
    first=__shfl_sync(0xffffffff,first,0);
    for (uint i=lane;i<((count+15)&~15u);i+=32) {
        wm_tile *tile=tiles+first+i/16;
        if (!(i%16)) {
            tile->expert=blockIdx.x;
            // A warp can use the same weights for up to four groups
            // of eight slots. The second half is gathered as usual.
            tile->span=i%32 ? 0 : min(4u,(count-i+7)/8);
        }
        tile->slots[i%16]=i<count ? matches[i] : ~0u;
    }
}

// Reduce in the original top-k order, independent of tile scheduling.
__global__ void wm_experts_tile_reduce(float *out,const float *parts,const float *choices,wm_params p) {
    uint i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=p.stride) return;
    float v=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        uint slot=blockIdx.y*p.headsPerKV+j;
        v+=parts[slot*p.stride+i]*choices[2*slot+1];
    }
    out[blockIdx.y*p.outStep+i]=v;
}
