WM_KERNEL(wm_experts_shared) {
    float gate=wm_sigmoid(wm_float(w[0]));
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=x[i]+gate*y[i];
}
