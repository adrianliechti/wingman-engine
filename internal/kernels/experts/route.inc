WM_KERNEL(wm_experts_route) {
    // Rank by decreasing score, breaking ties by increasing expert id.
    // The previous winner bounds the next search without a list of picks.
    float sum=0, first=0, previous=0;
    uint last=0;
    for (uint i=0;i<p.stride;i++) {
        uint best=p.width;
        float peak=-3.4028234e38f;
        for (uint j=lane;j<p.width;j+=WM_LANES) {
            float score=x[j];
            if (i && (score>previous || (score==previous && j<=last))) continue;
            if (score>peak) { best=j; peak=score; }
        }
        previous=wm_max(peak);
        last=uint(-wm_max(-float(peak==previous ? best : p.width)));
        if (i==0) first=previous;
        float prob=exp(previous-first);
        if (lane==0) {
            out[2*i]=float(last);
            out[2*i+1]=prob;
        }
        sum+=prob;
    }
    if (lane==0) for (uint i=0;i<p.stride;i++) {
        out[2*i+1]/=sum;
        if (p.headsPerKV) out[2*i+1]*=y[uint(out[2*i])];
    }
}
