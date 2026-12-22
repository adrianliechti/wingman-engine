// DSpark predicts each token from the previous ID. Factor the Markov
// output W(x_i + H z_i + b) into W x_i + (W H) z_i + W b. W is shared
// with the target, so all masked rows can read it together. Only the
// rank-256 correction has to run after each preceding prediction.
static inline bool wm_draft_dspark_can_fold(const wm_op *ops) {
    const wm_op &h=ops[0], &add=ops[1], &v=ops[2];
    return h.params.iteration && h.params.width==256 && h.params.format==1 && h.groups==2304 &&
        add.kind==DRAFT_DSPARK_ADD && add.params.width==h.groups && add.out==h.out &&
        v.kind==PROJECTION_DENSE && v.x==h.out && v.params.width==h.groups && v.params.format==1 &&
        v.params.elements%h.groups==0 && v.params.elements/h.groups%64==0 &&
        v.groups<=v.params.elements/h.groups;
}

__global__ void wm_draft_dspark_transpose(float *out,const uint *w,const float *bias) {
    uint col=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    out[r*2304+col]=r==256 ? bias[col] : wm_read(w,col*256+r,1,2304*256);
}

__global__ void wm_draft_dspark_correct(float *out,const float *base,const float *folded,const float *x,uint pitch,uint vocab) {
    uint row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=vocab) return;
    float v=folded[256*pitch+row];
    #pragma unroll 8
    for (uint i=0;i<256;i++) v+=folded[i*pitch+row]*x[i];
    out[row]=base[row]+v;
}
