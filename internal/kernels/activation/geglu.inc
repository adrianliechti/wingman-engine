WM_INLINE float wm_gelu_f(float a) {
    float z=0.7978845608f*a*(1.0f+0.044715f*a*a);
    return 0.5f*a*(1.0f+tanh(fmax(-20.0f,fmin(20.0f,z))));
}

WM_KERNEL(wm_activation_geglu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i]=wm_gelu_f(x[i])*y[i];
}
