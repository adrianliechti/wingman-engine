WM_KERNEL(wm_embedding_ple) {
    uint start=row*p.width;
    float dotp=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) dotp+=x[start+i]*y[start+i];
    dotp=wm_sum(dotp)/sqrt(float(p.width));
    float magnitude=sqrt(fmax(1e-6f,fabs(dotp)));
    float gate=wm_sigmoid(dotp<0 ? -magnitude : (dotp>0 ? magnitude : 0.0f));
    for (uint i=lane;i<p.width;i+=WM_LANES) out[start+i]=gate*wm_float(w[i]);
}
