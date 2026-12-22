// Both sides of a DFlash-2 sublayer use coefficients predicted from
// its normalized input. A coefficient is shared by 16 adjacent channels.
WM_KERNEL(wm_draft_dflash_conv) {
    uint side=p.headsPerKV, groups=p.width/16;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        uint base=2*side*p.width+i, delta=2*side*groups+i/16;
        float v=x[i]*(wm_float(w[base])+y[delta]);
        if (p.position>p.origin) v+=(x-p.xStep)[i]*(wm_float(w[base+p.width])+y[delta+groups]);
        out[i]=v;
    }
}

// Select the highest 16 unary scores from 512 raw logits or pairs of
// (token, score). Subsequent passes merge the partition shortlists.
WM_TOKEN_KERNEL(wm_draft_dflash_top) {
    out+=row*2*p.stride;
    if (p.position==p.origin) {
        for (uint i=lane;i<p.stride;i+=WM_LANES) {
            out[2*i]=float(p.token);
            out[2*i+1]=0;
        }
        return;
    }
    uint start=row*512, last=0;
    float previous=0;
    for (uint k=0;k<p.stride;k++) {
        uint best=0xffffffu;
        float peak=-3.4028234e38f;
        for (uint j=start+lane;j<start+512 && j<p.width;j+=WM_LANES) {
            uint id=p.headsPerKV ? uint(x[2*j]) : j;
            float score=p.headsPerKV ? x[2*j+1] : x[j];
            if (k && (score>previous || (score==previous && id<=last))) continue;
            if (score>peak || (score==peak && id<best)) {best=id; peak=score;}
        }
        previous=wm_max(peak);
        last=uint(-wm_max(-float(peak==previous ? best : 0xffffffu)));
        if (!lane) {
            out[2*k]=float(last);
            out[2*k+1]=previous;
        }
    }
}

// Project each shortlisted predecessor into the current selector state.
WM_KERNEL(wm_draft_dflash_codes) {
    if (p.position==p.origin) return;
    uint id=uint((x-p.xStep)[2*row]);
    bool valid=id<p.elements/p.width;
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[row*p.width+i]=valid ? y[i]*wm_read(w,id*p.width+i,p.format,p.elements) : 0;
}

// Score all predecessor/successor pairs. Transfer only a 16 by 16 matrix
// and 16 token ids per row to the host for sequential path selection.
WM_KERNEL(wm_draft_dflash_edges) {
    if (p.position==p.origin) return;
    uint next=row%p.stride, id=uint(y[2*next]);
    float score=wm_sum(wm_dot(w,x+(row/p.stride)*p.width,id<p.elements/p.width ? id*p.width : 0,p,lane));
    if (!lane) {
        out[row]=score+y[2*next+1];
        if (row<p.stride) out[p.groups+row]=float(id);
    }
}
