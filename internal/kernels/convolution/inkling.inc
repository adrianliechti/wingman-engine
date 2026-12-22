// K/V on global layers use a per-head dynamic filter and static weights
// in lag order. Ordinary four-tap filters run from oldest to newest.
WM_KERNEL(wm_convolution_inkling) {
    WM_DEVICE float *ring=out+p.state;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        for (uint t=0;t<p.batch;t++) {
            uint pos=p.position+t;
            float raw=x[t*p.xStep+i], v=raw;
            for (uint lag=0;lag<4 && lag<=pos;lag++) {
                float tap=lag ? ring[((pos-lag)%3)*p.width+i] : raw;
                float k=p.stride ? y[lag*p.width+i]+wm_float(w[t*p.wStep+(i/p.stride)*4+lag]) : y[i*4+3-lag];
                v+=tap*k;
            }
            ring[(pos%3)*p.width+i]=raw;
            if (p.undo && t+1<p.batch) {
                for (uint j=0;j<3;j++)
                    ring[(t+1)*p.undo+j*p.width+i]=ring[j*p.width+i];
            }
            out[t*p.outStep+i]=v*(p.stride ? 1.f/3.f : 0.4472135954999579f);
        }
    }
}
