WM_KERNEL(wm_activation_sqrelu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float v=fmax(0.0f,16.0f*tanh(x[i]/16.0f));
        out[i]=v*v;
    }
}
