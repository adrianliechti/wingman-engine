WM_KERNEL(wm_activation_head_gate) {
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[row*p.width+i]=x[row*p.width+i]*wm_sigmoid(y[(p.headsPerKV ? row : 2*row+1)*p.width+i]);
}
