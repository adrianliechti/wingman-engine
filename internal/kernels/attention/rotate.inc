// Rotate pairs of channels in one head of an image encoder's queries or
// keys, in place or into another buffer. y holds a cosine and sine per pair.
// state selects how the checkpoint pairs channels: the two halves of a head,
// neighbors, or the two quarters that share a spatial axis.
WM_KERNEL(wm_attention_rotate) {
    uint d=p.width, off=row*d;
    for (uint j=lane;j<d/2;j+=WM_LANES) {
        uint a=j, step=d/2;
        if (p.state==1) {
            a=2*j;
            step=1;
        } else if (p.state==2) {
            step=d/4;
            a=j+j/step*step;
        }
        float u=x[off+a], v=x[off+a+step];
        out[off+a]=u*y[2*j]-v*y[2*j+1];
        out[off+a+step]=u*y[2*j+1]+v*y[2*j];
    }
}
