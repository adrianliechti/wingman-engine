WM_KERNEL(wm_recurrent_decay) {
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float t=x[i]+wm_float(w[i]);
        // Preserve the small negative tail where 1 + u rounds to one.
        float u=exp(-fabs(t));
        float tail=u<0.01f ? u*(1.0f-u*(0.5f-u/3.0f)) : log(1.0f+u);
        float softplus=fmax(t,0.0f)+tail;
        out[i]=exp(-exp(y[i])*softplus);
    }
}
