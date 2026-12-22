// Each complete group of four keys contributes its mean, normalized and
// rotated at the group's first position. The partial tail is always visible.
WM_KERNEL(wm_attention_pool) {
    // Only the recursive predictor rotates its partial sums. The target
    // uses the separate rollback state for the whole recurrent block.
    uint src=p.state, dst=p.state;
    if (p.headsPerKV) {
        src+=(p.position%4)*p.width;
        dst+=((p.position+p.batch)%4)*p.width;
    }
    // The last group also owns the state used by the next batch.
    uint first=row*4, end=row+1==p.groups ? p.batch : first+4;
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float v=p.position%4==0 ? 0.0f : out[src+i];
        for (uint t=first;t<end;t++) {
            if ((p.position+t)%4==0) v=0;
            v+=x[t*p.xStep+p.stride+i]*0.25f;
            if (p.undo && t+1<p.batch) out[p.state+(t+1)*p.undo+i]=v;
            out[t*p.outStep+i]=v;
        }
        if (end==p.batch) out[dst+i]=v;
    }
}
