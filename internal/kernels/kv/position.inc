WM_INLINE uint wm_slot(uint position, wm_params p) {
    return p.slots ? position%p.slots : position;
}

WM_INLINE uint wm_visible(wm_params p) {
    return p.window && p.position+1>p.window ? p.window : p.position+1;
}
