// Produce the same affine group layout as checkpoint.Weight, directly in
// the diffusion cache. Each SIMD group owns a complete group of 32 or 64.
WM_INLINE uint wm_image_bf16(float v) {
    uint b=wm_bits(v);
    return (b+0x7fffu+((b>>16)&1u))>>16;
}
WM_KERNEL(wm_projection_pack) {
    const uint bits=p.width, size=bits==4 ? 32 : 64, start=row*size;
    float lo=3.4028234e38f, hi=-lo;
    for (uint i=lane;i<size;i+=WM_LANES) {
        float v=wm_read(w,start+i,p.format,p.elements);
        lo=fmin(lo,v);
        hi=fmax(hi,v);
    }
    lo=-wm_max(-lo);
    hi=wm_max(hi);
    float s=(hi-lo)/float((1u<<bits)-1), b=lo;
    WM_DEVICE uint *dst=reinterpret_cast<WM_DEVICE uint *>(out);
    if (bits==4) {
        // Two least-squares updates, bounding the clipping at both ends.
        for (uint pass=0;pass<2 && s>0.0f;pass++) {
            float sum=0.0f, sq=0.0f, qsum=0.0f, q2=0.0f;
            for (uint i=lane;i<size;i+=WM_LANES) {
                float v=wm_read(w,start+i,p.format,p.elements);
                float q=floor(fmin(15.0f,fmax(0.0f,(v-b)/s+0.5f)));
                sum+=v; sq+=v*q; qsum+=q; q2+=q*q;
            }
            sum=wm_sum(sum); sq=wm_sum(sq); qsum=wm_sum(qsum); q2=wm_sum(q2);
            float denom=32.0f*q2-qsum*qsum;
            if (denom<=0.0f) break;
            s=fmax((hi-lo)/16.0f,(32.0f*sq-sum*qsum)/denom);
            b=fmax(hi-15.5f*s,fmin(lo+0.5f*s,(sum-s*qsum)/32.0f));
        }
        uint pair=wm_image_bf16(s)|(wm_image_bf16(b)<<16);
        if (lane==0) dst[p.elements/8+row]=pair;
        s=wm_float(pair<<16);
        b=wm_float(pair&0xffff0000u);
    } else if (lane==0) {
        out[p.elements/4+row]=s;
        out[p.elements/4+p.elements/64+row]=b;
    }
    const uint perWord=32/bits;
    for (uint i=lane;i<size/perWord;i+=WM_LANES) {
        uint word=0;
        if (s>0.0f) for (uint j=0;j<perWord;j++) {
            float v=wm_read(w,start+i*perWord+j,p.format,p.elements);
            uint code=uint(fmin(float((1u<<bits)-1),fmax(0.0f,(v-b)/s+0.5f)));
            word|=code<<(j*bits);
        }
        dst[start/perWord+i]=word;
    }
}
