#include <cstring>
#include <vector>

// Only one target program is active at a time. The command list includes
// all bound KV and scratch addresses, which can change on a session switch
// or a cache resize. Never retain a pointer to the caller's command list.
struct DecodeGraph {
    cudaGraphExec_t exec=nullptr;
    std::vector<wm_op> signature;
    uint first=0, until=0;
    bool capturing=false, disabled=false;

    void clear() {
        if (exec) cudaGraphExecDestroy(exec);
        exec=nullptr;
        signature.clear();
    }

    // Size the score and index grids for the largest prefix in a short
    // interval. Extra blocks exit on the actual device-side key count.
    // Split intervals wherever the host changes the kernel or its layout.
    void range(const wm_op *ops,int count,uint pos) {
        uint step=pos<256 ? 64 : pos<1024 ? 256 : pos<4096 ? 512 : 1024;
        first=pos/step*step;
        until=first+step;
        auto split=[&](uint boundary) {
            if (boundary<=pos) first=std::max(first,boundary);
            else until=std::min(until,boundary);
        };
        split(64);
        split(WM_QWEN_BUDGET);
        split(8192);
        for (int i=0;i<count;i++) {
            auto &op=ops[i];
            split(op.minPosition);
            if (op.params.indexed==WM_SELECTED_KEYS) split(op.params.window);
            if (op.kind==ATTENTION_SELECT_BLOCKS) split(op.params.stride*4);
            if (op.kind==ATTENTION_MISTRAL_SELECT) {
                split(1023);
                split(op.params.stride);
            }
        }
    }

    template<class Emit>
    cudaError_t run(cudaStream_t stream,const wm_op *ops,int count,uint pos,bool &replayed,Emit emit) {
        if (disabled) return emit(pos);
        if (exec && first<=pos && pos<until && signature.size()==size_t(count) &&
            !std::memcmp(ops,signature.data(),count*sizeof(wm_op))) {
            replayed=true;
            return cudaGraphLaunch(exec,stream);
        }
        clear();
        range(ops,count,pos);
        cudaGraph_t graph=nullptr;
        cudaError_t rc=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
        if (rc==cudaSuccess) {
            capturing=true;
            rc=emit(until-1);
            capturing=false;
            cudaError_t end=cudaStreamEndCapture(stream,&graph);
            if (rc==cudaSuccess) rc=end;
        }
        if (rc==cudaSuccess) {
#if CUDART_VERSION >= 12000
            rc=cudaGraphInstantiate(&exec,graph,0);
#else
            rc=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
#endif
        }
        if (graph) cudaGraphDestroy(graph);
        if (rc!=cudaSuccess) {
            // No kernels ran during capture. A first-use workspace resize
            // can be retried after one ordinary decode. Unsupported capture
            // falls back permanently. Never retry an actual launch error.
            disabled=rc!=cudaErrorMemoryAllocation;
            cudaGetLastError();
            return emit(pos);
        }
        signature.assign(ops,ops+count);
        return cudaGraphLaunch(exec,stream);
    }
};
