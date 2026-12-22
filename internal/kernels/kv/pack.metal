// The four channels share a scale. Aligned quartets never cross
// a packed word, even when the cache stores eight 4-bit values per word.
inline float4 wm_kv_codes(device const float *values, uint i, uint bits, thread float &scale) {
    uint base=(i/32)*(bits+1), shift=(i%32)*bits;
    uint word=as_type<uint>(values[base+1+shift/32])>>(shift%32);
    uint4 codes=(uint4(word)>>(uint4(0,1,2,3)*bits))&((1u<<bits)-1);
    scale=values[base];
    return float4(codes)-float((1u<<(bits-1))-1);
}

inline float4 wm_kv_vector(device const float *values, uint i, uint bits) {
    if (!bits) return *reinterpret_cast<device const float4 *>(values+i);
    float scale;
    float4 codes=wm_kv_codes(values,i,bits,scale);
    return codes*scale;
}
