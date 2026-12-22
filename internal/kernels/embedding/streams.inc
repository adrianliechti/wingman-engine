WM_TOKEN_KERNEL(wm_embedding_streams) {
    float scale=p.queryScale>0 ? p.queryScale : 1.0f;
    for (uint i=lane; i<p.width; i+=WM_LANES) {
        float v=p.headsPerKV && p.token>=p.headsPerKV ?
            y[(p.token-p.headsPerKV)*p.width+i] : wm_read(w,p.token*p.width+i,p.format,p.elements);
        out[row*p.width+i]=v*scale;
    }
}
