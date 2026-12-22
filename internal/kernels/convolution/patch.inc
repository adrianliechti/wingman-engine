// Gather 3x3 patches in the checkpoint's native OIHW weight order. The
// source is channels-last. state=2 folds nearest-neighbor upsampling into
// the address calculation, including zero padding at the enlarged edge.
WM_KERNEL(wm_convolution_patch) {
    uint width=p.stride*p.state, height=p.window*p.state;
    uint px=p.position%width, py=p.position/width;
    for (uint c=row*WM_LANES+lane;c<p.width;c+=p.groups*WM_LANES) {
        for (uint i=0;i<9;i++) {
            uint x0=px+i%3-1, y0=py+i/3-1;
            float v=0.0f;
            if (x0<width && y0<height)
                v=x[((y0/p.state)*p.stride+x0/p.state)*p.width+c];
            out[c*9+i]=v;
        }
    }
}
