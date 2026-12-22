WM_INLINE float wm_sigmoid(float v) { return 1.0f/(1.0f+exp(-v)); }
WM_INLINE float wm_silu_f(float v) { return v*wm_sigmoid(v); }

WM_KERNEL(wm_activation_silu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=wm_silu_f(x[i]/float(p.stride));
}
