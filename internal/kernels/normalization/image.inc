// One group normalizes one channels-last VAE pixel in place. Its neighbors
// consume the activated pixel in the following im2col dispatch.
WM_KERNEL(wm_normalization_image) {
    uint start=row*p.width;
    float ss=0.0f;
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float a=x[start+j];
        ss+=a*a;
    }
    float scale=1.0f/sqrt(fmax(wm_sum(ss)/float(p.width),1e-30f));
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float a=x[start+j]*scale*y[j];
        out[start+j]=a/(1.0f+exp(-a));
    }
}
