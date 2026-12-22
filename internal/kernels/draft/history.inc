// Preserve the pre-mixer streams or concatenate a selected target layer
// into a batched feature vector for a parallel draft model.
WM_KERNEL(wm_draft_tap) {
    uint offset=p.position*p.stride+p.headsPerKV;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[offset+i]=x[i];
}

WM_KERNEL(wm_draft_history) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=x[p.position*p.stride+i];
}
