// Q and relative states have learned scales. Global queries also grow
// logarithmically beyond 8192. Keys use L2 clipping, values use RMS.
WM_KERNEL(wm_normalization_inkling_clip) {
    uint base=row*p.width;
    uint dst=wm_slot(p.position,p)*p.stride+base;
    float ss=0;
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float v=x[base+j];
        if (p.headsPerKV<2) v*=y[base+j];
        out[dst+j]=v;
        ss+=v*v;
    }
    ss=wm_sum(ss);
    float gain=p.headsPerKV==3 ? 1.f/sqrt(ss/float(p.width)+p.eps) :
        fmin(1.f,p.queryScale/(sqrt(ss)+1.e-6f));
    if (p.headsPerKV==1 && p.position>=8192)
        gain*=1.f+0.1f*log(float(p.position+1)/8192.f);
    for (uint j=lane;j<p.width;j+=WM_LANES) out[dst+j]*=gain;
}
