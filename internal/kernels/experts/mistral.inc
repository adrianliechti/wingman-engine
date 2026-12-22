// Selection uses an additive balancing bias. The mixing weights use
// the original sigmoid scores and the checkpoint's routed scale.
WM_KERNEL(wm_experts_mistral_route) {
    float previous=0, sum=0;
    uint last=0;
    for (uint i=0;i<p.stride;i++) {
        float peak=-3.4028234e38f;
        uint best=p.width;
        for (uint j=lane;j<p.width;j+=WM_LANES) {
            float score=wm_sigmoid(x[j])+y[j];
            if (i && (score>previous || (score==previous && j<=last))) continue;
            if (score>peak) {peak=score; best=j;}
        }
        previous=wm_max(peak);
        last=uint(-wm_max(-float(peak==previous ? best : p.width)));
        float value=wm_sigmoid(x[last]);
        sum+=value;
        if (!lane) {out[2*i]=float(last); out[2*i+1]=value;}
    }
    if (!lane) for (uint i=0;i<p.stride;i++) out[2*i+1]*=(p.queryScale!=0.f ? p.queryScale : 3.16f)/sum;
}
