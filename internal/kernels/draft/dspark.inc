// DSpark reads four depths of the target. Each attention layer and
// the recurrent head use a separate learned distribution over them.
WM_KERNEL(wm_draft_dspark_mix) {
    float weights[4],peak=-3.4028234e38f;
    for (uint j=0;j<4;j++) {
        weights[j]=wm_float(w[4*p.stride+j]);
        peak=fmax(peak,weights[j]);
    }
    float den=0;
    for (uint j=0;j<4;j++) {
        weights[j]=exp(weights[j]-peak);
        den+=weights[j];
    }
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float v=0;
        for (uint j=0;j<4;j++) v+=x[j*p.width+i]*weights[j];
        v/=den;
        out[i]=v;
        ss+=v*v;
    }
    float scale=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[i]*=scale*y[i];
}

WM_KERNEL(wm_draft_dspark_mask) {
    if (p.position==p.origin) return;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=y[i];
}

WM_KERNEL(wm_draft_dspark_context) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        out[i]=x[i];
        out[p.width+i]=y[(p.origin-1)*p.width+i];
    }
}

// Layout before the recurrent projection is [state, token, hidden, context].
// The previous step left its state in the second rank-sized segment.
WM_TOKEN_KERNEL(wm_draft_dspark_input) {
    uint rank=p.stride, id=p.iteration==1 ? p.token : uint(x[p.iteration-2]);
    for (uint i=row*WM_LANES+lane;i<rank;i+=p.groups*WM_LANES) {
        out[i]=p.iteration==1 ? 0.f : out[rank+i];
        out[rank+i]=id<p.elements/rank ? wm_read(w,id*rank+i,p.format,p.elements) : 0.f;
    }
    for (uint i=row*WM_LANES+lane;i<2*p.width;i+=p.groups*WM_LANES)
        out[2*rank+i]=y[2*p.width*p.iteration+i];
}

WM_KERNEL(wm_draft_dspark_gate) {
    uint r=p.width;
    for (uint i=row*WM_LANES+lane;i<r;i+=p.groups*WM_LANES) {
        float g=wm_sigmoid(x[i]+y[i]);
        out[r+i]=g*out[i]+(1.f-g)*tanh(x[r+i]+y[r+i]);
        out[i]=tanh(x[2*r+i]+y[2*r+i]);
    }
}

WM_KERNEL(wm_draft_dspark_add) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i]+=y[i]+x[2*p.width*p.iteration+i];
}

WM_KERNEL(wm_draft_dspark_pick) {
    bool merge=p.headsPerKV!=0;
    uint winner=0xffffffu;
    float best=-3.4028234e38f;
    for (uint i=row*512+lane;i<p.width && (merge || i<row*512+512);i+=WM_LANES) {
        float v=merge ? x[2*i+1] : x[i];
        uint id=merge ? uint(x[2*i]) : i;
        if (v>best || (v==best && id<winner)) { best=v; winner=id; }
    }
    float peak=wm_max(best);
    float first=-wm_max(-float(best==peak ? winner : 0xffffffu));
    if (!lane) {
        if (merge) out[p.iteration-1]=first;
        else { out[2*row]=first; out[2*row+1]=peak; }
    }
}
