// Direct GQA keeps one result in registers. Packed queries have p.state
// preceding keys. Decoder images use token pitches and absolute KV
// positions, including the sliding ring.
WM_KERNEL(wm_attention_causal) {
    bool image=p.xStep!=0;
    uint d=p.width, head=image ? row : row%p.slots;
    uint pos=image ? p.position : p.state+row/p.slots;
    uint first=p.window && pos+1>p.window ? pos+1-p.window : 0;
    uint last=image && p.window ? p.origin+p.batch-1 : pos;
    WM_DEVICE const float *values=reinterpret_cast<WM_DEVICE const float *>(w);
    uint base=head/p.headsPerKV*d;
    float query[512/WM_LANES], acc[512/WM_LANES];
    for (uint i=0;i<512/WM_LANES;i++) {
        uint col=i*WM_LANES+lane;
        query[i]=col<d ? x[row*d+col] : 0.0f;
        acc[i]=0.0f;
    }
    float peak=-3.4028234e38f, sum=0.0f;
    for (uint t=first;t<=last;t++) {
        uint off=(image ? wm_slot(t,p) : t)*p.stride+base;
        float score=0.0f;
        for (uint i=0;i<512/WM_LANES;i++) {
            uint col=i*WM_LANES+lane;
            if (col<d) score+=query[i]*wm_kv(y,off+col,p.kvBits);
        }
        score=wm_sum(score)*p.queryScale;
        float next=fmax(peak,score), rescale=exp(peak-next), prob=exp(score-next);
        sum=sum*rescale+prob;
        peak=next;
        for (uint i=0;i<512/WM_LANES;i++) {
            uint col=i*WM_LANES+lane;
            if (col<d) acc[i]=acc[i]*rescale+prob*wm_kv(values,off+col,p.kvBits);
        }
    }
    for (uint i=0;i<512/WM_LANES;i++) {
        uint col=i*WM_LANES+lane;
        if (col<d) out[row*d+col]=acc[i]/sum;
    }
}
