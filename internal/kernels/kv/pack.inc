// One scale and 4 or 8 packed 32-bit words per group of 32 channels.
// Read and write the codes as integers, including bit patterns that are NaNs.
WM_KERNEL(wm_kv_pack) {
    uint bits=p.kvBits, per=32/bits, zero=(1u<<(bits-1))-1;
    uint base=(wm_slot(p.position,p)*(p.stride/32)+row)*(bits+1);
    float peak=0;
    for (uint j=lane;j<32;j+=WM_LANES) peak=fmax(peak,fabs(x[row*32+j]));
    float scale=wm_max(peak)/float(zero);
    if (!lane) out[base]=scale;
    for (uint i=lane;i<bits;i+=WM_LANES) {
        uint word=0;
        for (uint k=0;k<per;k++) {
            float v=x[row*32+i*per+k];
            uint q=scale==0 ? zero : uint(v/scale+float(zero)+0.5f);
            word|=q<<(k*bits);
        }
        reinterpret_cast<WM_DEVICE uint *>(out)[base+1+i]=word;
    }
}
WM_INLINE float wm_kv(WM_DEVICE const float *cache, uint index, uint bits) {
    if (!bits) return cache[index];
    uint base=(index/32)*(bits+1), j=(index%32)*bits;
    uint word=reinterpret_cast<WM_DEVICE const uint *>(cache)[base+1+j/32];
    uint q=(word>>(j%32))&((1u<<bits)-1);
    return (float(q)-float((1u<<(bits-1))-1))*cache[base];
}
