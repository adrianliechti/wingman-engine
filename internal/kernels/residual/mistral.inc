// Mistral 5 Nano wide residual read and gated update.
WM_KERNEL(wm_residual_mistral_read) {
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) {
        float v=0;
        for (uint j=0;j<p.stride;j++) v+=x[j*p.width+i]*wm_sigmoid(y[j]);
        out[i]=v;
    }
}
WM_KERNEL(wm_residual_mistral_write) {
    float keep=1.0f-0.1f*wm_sigmoid(-wm_float(w[row]));
    float gain=2.0f*wm_sigmoid(y[row]);
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) {
        uint j=row*p.width+i;
        out[j]=keep*out[j]+gain*x[i];
    }
}
