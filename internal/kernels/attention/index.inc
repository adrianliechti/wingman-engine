WM_KERNEL(wm_attention_index_score) {
    uint complete=(p.position+1)/4;
    if (complete<=p.stride || row>=complete) return;
    float score=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        float v=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) v+=x[j*p.width+i]*y[row*p.width+i];
        score+=fmax(0.0f,wm_sum(v));
    }
    if (lane==0) out[row]=score/sqrt(float(p.width));
}
