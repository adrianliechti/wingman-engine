template<int Steps,int Columns>
__global__ void wm_recurrent_delta_scan(float *__restrict__ out,const float *__restrict__ x,
                             const float *__restrict__ decays,const float *__restrict__ gates,wm_params p) {
    const uint lane=threadIdx.x, head=blockIdx.y;
    const uint dim=Steps==1 ? 128 : p.stride;
    const uint col=(blockIdx.x*blockDim.y+threadIdx.y)*Columns;
    if (col>=dim) return;
    uint qdim=Steps==1 ? p.stride : gridDim.y*128;
    wm_scan128<Steps,Columns>(out,x,decays,gates,p,head,col,qdim,lane);
}
