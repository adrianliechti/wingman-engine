// Use ds4's register-resident online softmax. Reuse the same K/V lanes for
// four neighboring queries per SIMD group. state is the number of keys.
// Bidirectional diffusion uses window for a clean prefix in x. For causal
// text, all keys are contiguous and window limits the visible history.
WM_KERNEL(wm_attention_grouped) {
    const uint d=p.width, head=row%p.slots, first=4*(row/p.slots);
    const uint pos=p.state-p.elements+first;
    const uint count=p.bidirectional || pos+4>p.state ? p.state : pos+4;
    const uint start=!p.bidirectional && p.window && pos+1>p.window ? pos+1-p.window : 0;
    const uint base=head/p.headsPerKV*d, pitch=p.slots*d;
    const uint pre=p.bidirectional ? p.window : 0, prefix=pre*p.stride;
    float q[4][128/WM_LANES], acc[4][128/WM_LANES];
    float peak[4], sum[4];
    for (uint j=0;j<4;j++) {
        uint off=(first+j)*pitch+head*d;
        for (uint i=0;i<128/WM_LANES;i++) {
            uint col=i*WM_LANES+lane;
            q[j][i]=first+j<p.elements && col<d ? x[2*prefix+off+col] : 0.0f;
            acc[j][i]=0.0f;
        }
        peak[j]=-3.4028234e38f;
        sum[j]=0.0f;
    }
    for (uint t=start;t<count;t++) {
        bool clean=t<pre;
        uint off=base+(clean ? t : t-pre)*p.stride;
        float k[128/WM_LANES], v[128/WM_LANES];
        for (uint i=0;i<128/WM_LANES;i++) {
            uint col=i*WM_LANES+lane;
            k[i]=col<d ? (clean ? x[off+col] : y[off+col]) : 0.0f;
            v[i]=col<d ? (clean ? x[prefix+off+col] : wm_float(w[off+col])) : 0.0f;
        }
        for (uint j=0;j<4;j++) {
            if (!p.bidirectional && (t>pos+j || (p.window && t+p.window<=pos+j))) continue;
            float score=0.0f;
            for (uint i=0;i<128/WM_LANES;i++) score+=q[j][i]*k[i];
            score=wm_sum(score)*p.queryScale;
            float next=fmax(peak[j],score);
            float rescale=exp(peak[j]-next), prob=exp(score-next);
            sum[j]=sum[j]*rescale+prob;
            peak[j]=next;
            for (uint i=0;i<128/WM_LANES;i++)
                acc[j][i]=acc[j][i]*rescale+prob*v[i];
        }
    }
    for (uint j=0;j<4;j++) {
        uint off=(first+j)*pitch+head*d;
        for (uint i=0;i<128/WM_LANES;i++) {
            uint col=i*WM_LANES+lane;
            if (first+j<p.elements && col<d) out[off+col]=acc[j][i]/sum[j];
        }
    }
}

// Each flow matching branch sees three rows (acoustic sample, time, text).
// The conditional and unconditional branches share a projection batch,
// with independent, fully visible attention. K and V point at row zero.
WM_KERNEL(wm_attention_triplet) {
    uint d=p.width, first=(p.position/3)*3;
    uint base=first*p.stride+(row/p.headsPerKV)*d;
    float scores[3];
    for (uint j=0;j<3;j++) {
        float dot=0;
        for (uint i=lane;i<d;i+=WM_LANES) dot+=x[row*d+i]*y[base+j*p.stride+i];
        scores[j]=wm_sum(dot)*p.queryScale;
    }
    float peak=fmax(scores[0],fmax(scores[1],scores[2]));
    float sum=0;
    for (uint j=0;j<3;j++) {
        scores[j]=exp(scores[j]-peak);
        sum+=scores[j];
    }
    for (uint i=lane;i<d;i+=WM_LANES) {
        float value=0;
        for (uint j=0;j<3;j++) value+=scores[j]*wm_float(w[base+j*p.stride+i]);
        out[row*d+i]=value/sum;
    }
}
