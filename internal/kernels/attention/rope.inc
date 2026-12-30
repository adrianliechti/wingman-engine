// Q and its sigmoid gate are interleaved by head. Only the first quarter
// of each Q/K head is rotary for Qwen4.
WM_INLINE void wm_rope_at(WM_DEVICE float *out, WM_DEVICE const float *x, WM_DEVICE const float *y,
                          wm_params p, uint row, uint lane, uint position, WM_DEVICE const uint *coords = nullptr) {
    // Layouts 1 and 2 are regular K and interleaved Q. The index
    // query (3) and pooled key (4) have half the regular head width.
    // Only completed blocks are queried. A partial block would race the
    // other positions writing the same pooled key in this dispatch.
    if (p.headsPerKV==4 && p.position%4!=3) return;
    uint src=row*p.width*(p.headsPerKV==2 ? 2 : 1);
    uint step=p.headsPerKV==4 ? p.position/4 : p.position;
    uint anglePos=p.headsPerKV==4 ? step*4 : position;
    uint dst=wm_slot(step,p)*p.stride+row*p.width;
    // Voxtral uses raw projected Q/K and unnormalized values.
    if (p.headsPerKV==11) {
        for (uint i=lane;i<p.width;i+=WM_LANES) out[dst+i]=x[src+i];
        return;
    }
    if (p.headsPerKV==9 || p.headsPerKV==10) {
        uint n=p.width/2;
        for (uint i=lane;i<n;i+=WM_LANES) {
            uint j=p.headsPerKV==9 ? i : 2*i;
            uint k=p.headsPerKV==9 ? i+n : 2*i+1;
            float angle=float(anglePos)*pow(p.theta,-float(i)/float(n));
            float cs=cos(angle),sn=sin(angle);
            float a=x[src+j],b=x[src+k];
            out[dst+j]=a*cs-b*sn;
            out[dst+k]=a*sn+b*cs;
        }
        return;
    }
    uint pairs=p.width/(p.headsPerKV>2 ? 4 : 8);
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[src+i]*x[src+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    // Muse has no learned Q/K gain, and applies RoPE to all or none of the head.
    if (p.queryScale>0) scale*=p.queryScale;
    if (p.headsPerKV==6) {
        for (uint i=lane;i<p.width;i+=WM_LANES) out[dst+i]=x[src+i]*scale;
        return;
    }
    // DFlash and Gemma use learned gains. Gemma's global layers
    // rotate a quarter of the pairs, keeping the full half-head distance.
    if (p.headsPerKV==5 || p.headsPerKV>=7) pairs=p.width/2;
    for (uint i=lane;i<pairs;i+=WM_LANES) {
        float a=x[src+i]*scale*(p.headsPerKV>=7 ? y[i] : p.headsPerKV==5 ? 1.0f : 1.0f+y[i]);
        float b=x[src+i+pairs]*scale*(p.headsPerKV>=7 ? y[i+pairs] : p.headsPerKV==5 ? 1.0f : 1.0f+y[i+pairs]);
        if (p.headsPerKV==8 && i>=pairs/4) {
            out[dst+i]=a;
            out[dst+i+pairs]=b;
            continue;
        }
        uint coordinate=p.mrope ? coords[3*anglePos+i%3] : anglePos;
        float angle=float(coordinate)*pow(p.theta,-float(i)/float(pairs));
        float cs=cos(angle),sn=sin(angle);
        out[dst+i]=a*cs-b*sn;
        out[dst+i+pairs]=a*sn+b*cs;
    }
    for (uint i=2*pairs+lane;i<p.width;i+=WM_LANES) out[dst+i]=x[src+i]*scale*(1.0f+y[i]);
}

WM_KERNEL(wm_attention_rope) {
    wm_rope_at(out,x,y,p,row,lane,p.position,w);
}
