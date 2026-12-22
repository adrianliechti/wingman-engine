WM_INLINE float wm_gate_value(float gate,float up) {
    return gate*up/(1.0f+exp(-gate));
}

WM_KERNEL(wm_activation_gate) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i] = wm_gate_value(x[i],y[i]);
}
