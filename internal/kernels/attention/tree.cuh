__global__ void wm_attention_tree_rope(float *out,const float *x,const float *gain,wm_params p,const wm_tree *tree) {
    unsigned int t=blockIdx.y;
    p.position+=t;
    wm_rope_at(out+t*p.outStep,x+t*p.xStep,gain,p,blockIdx.x,threadIdx.x,p.origin+tree->depth[t]);
}

__global__ void wm_attention_tree_softmax(float *out,const float *x,wm_params p,const wm_tree *tree) {
    unsigned int t=blockIdx.y;
    p.position+=tree->depth[t];
    wm_attention_softmax_body(out+t*p.outStep,x+t*p.xStep,nullptr,nullptr,p,blockIdx.x,threadIdx.x);
}

struct wm_kept_rows {
    unsigned char row[WM_TREE_ROWS];
    int count;
};

// Every source is at or after its destination and the rows are ordered.
// One thread moves the same channel of every retained row, in order.
__global__ void wm_attention_tree_keep(uint *data,wm_params p,wm_kept_rows path) {
    unsigned int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=p.stride) return;
    for (int i=1;i<path.count;i++) {
        unsigned int src=path.row[i];
        if (src!=i) data[wm_slot(p.position+i,p)*p.stride+c]=data[wm_slot(p.position+src,p)*p.stride+c];
    }
}
