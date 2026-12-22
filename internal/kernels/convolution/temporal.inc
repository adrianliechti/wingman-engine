// Gather odd-sized [tap,channel] windows from a time-major signal.
// position is absolute even when the output is computed in tiles.
WM_KERNEL(wm_convolution_temporal) {
    for (uint i=row*WM_LANES+lane;i<p.width*p.window;i+=p.groups*WM_LANES) {
        uint tap=i/p.width;
        uint t=p.position+(tap-p.window/2)*p.stride;
        out[i]=t<p.state ? x[t*p.width+i%p.width] : 0.0f;
    }
}
