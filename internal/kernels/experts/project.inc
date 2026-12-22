WM_INLINE float wm_ink_gate(float g,float u) {
    return 4.f*tanh(g/4.f)*wm_sigmoid(g)*(25.f*tanh(u/25.f));
}

WM_INLINE float wm_expert_gate(float v,wm_params p) {
    return p.gelu ? wm_gelu_f(v) : wm_silu_f(v);
}

WM_KERNEL(wm_experts_project_in) {
    uint expert=uint(y[2*(row/p.stride)]);
    if (p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8) {
        uint base=2*(expert*p.stride+row%p.stride)*p.width;
        float g=wm_sum(wm_dot(w,x,base,p,lane));
        float u=wm_sum(wm_dot(w,x,base+p.width,p,lane));
        if (!lane) out[row]=wm_ink_gate(g,u);
        return;
    }
    if (p.format==WM_MXFP4) {
        uint base=(expert*p.stride+row%p.stride)*p.width;
        float v=wm_sum(wm_dot(w,x,base,p,lane));
        if (!lane) {v=fmax(0.0f,16.0f*tanh(v/16.0f)); out[row]=v*v;}
        return;
    }
    uint base=(2*expert*p.stride+row%p.stride)*p.width;
    float g=wm_sum(wm_dot(w,x,base,p,lane));
    float u=wm_sum(wm_dot(w,x,base+p.stride*p.width,p,lane));
    if (lane==0) out[row]=wm_expert_gate(g,p)*u;
}

WM_KERNEL(wm_experts_project_out) {
    float sum=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        uint base=(uint(y[2*j])*p.stride+row)*p.width;
        float v=wm_dot(w,x+j*p.width,base,p,lane);
        sum+=v*y[2*j+1];
    }
    sum=wm_sum(sum);
    if (lane==0) out[row]=sum;
}
