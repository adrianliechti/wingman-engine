// The time-major activation is in-place. A channel has the same
// frequency at every position.
WM_KERNEL(wm_activation_snake) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float a=y[i%p.stride], v=x[i], s=sin(a*v);
        out[i]=v+s*s/(a+1e-9f);
    }
}
