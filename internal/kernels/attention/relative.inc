// Relative self-attention for S3Gen. Each SIMD group owns one query and
// head. X holds [queries, content bias, position bias], Y holds [keys,
// positions]. Walk the appropriate diagonal of the relative position table
// while accumulating a stable softmax, without materializing n*n scores.
WM_KERNEL(wm_attention_relative) {
    const uint n=p.elements, i=row/p.slots, base=row%p.slots*64;
    const uint pitch=p.slots*64;
    float content[64/WM_LANES], position[64/WM_LANES], acc[64/WM_LANES];
    for (uint a=0;a<64/WM_LANES;a++) {
        uint j=base+a*WM_LANES+lane;
        float q=x[i*pitch+j];
        content[a]=q+x[n*pitch+j];
        position[a]=q+x[(n+1)*pitch+j];
        acc[a]=0.0f;
    }
    float peak=-3.4028234e38f, sum=0.0f;
    for (uint t=0;t<n;t++) {
        uint key=t*pitch+base, rel=(2*n-1-i+t)*pitch+base;
        float score=0.0f;
        for (uint a=0;a<64/WM_LANES;a++) {
            uint col=a*WM_LANES+lane;
            score+=content[a]*y[key+col]+position[a]*y[rel+col];
        }
        score=wm_sum(score)*0.125f;
        float next=fmax(peak,score), rescale=exp(peak-next), prob=exp(score-next);
        peak=next;
        sum=sum*rescale+prob;
        for (uint a=0;a<64/WM_LANES;a++)
            acc[a]=acc[a]*rescale+prob*wm_float(w[key+a*WM_LANES+lane]);
    }
    for (uint a=0;a<64/WM_LANES;a++)
        out[i*pitch+base+a*WM_LANES+lane]=acc[a]/sum;
}
