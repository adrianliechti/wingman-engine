template<uint Stride>
__global__ void wm_convolution_causal_strip(float *out,const float *x,const float *weights,wm_params p) {
    uint i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=p.width) return;
    wm_conv_strip<Stride>(out,x,reinterpret_cast<const float4 *>(weights)[i],p,i,blockIdx.y);
}
