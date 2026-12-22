// Per-head RMSNorm followed by the interleaved spatial rotation. The
// query buffer starts with the clean prefix K/V, shared by all queries.
WM_KERNEL(wm_attention_image_qk) {
    uint d=p.width, off=row*d;
    float ss=0.0f;
    for (uint i=lane;i<d;i+=WM_LANES) ss+=x[off+i]*x[off+i];
    float inv=1.0f/sqrt(wm_sum(ss)/float(d)+p.eps);
    for (uint i=2*lane;i<d;i+=2*WM_LANES) {
        float a=x[off+i]*inv*wm_read(w,i,p.format,d);
        float b=x[off+i+1]*inv*wm_read(w,i+1,p.format,d);
        out[p.state+off+i]=a*y[i]-b*y[i+1];
        out[p.state+off+i+1]=b*y[i]+a*y[i+1];
    }
}
