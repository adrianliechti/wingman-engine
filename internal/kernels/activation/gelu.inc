// Qwen uses tanh GELU. For other vision towers approximate erf with
// Abramowitz and Stegun 7.1.26, since Metal has no native erf.
WM_KERNEL(wm_activation_gelu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float a=x[i]+y[i], v;
        if (p.state) {
            float z=0.7978845608f*a*(1.0f+0.044715f*a*a);
            v=tanh(fmax(-20.0f,fmin(20.0f,z)));
        } else {
            float z=fabs(a)*0.7071067812f;
            float t=1.0f/(1.0f+0.3275911f*z);
            float r=t*(0.254829592f+t*(-0.284496736f+t*(1.421413741f+t*(-1.453152027f+t*1.061405429f))));
            v=copysign(1.0f-r*exp(-z*z),a);
        }
        out[i]=0.5f*a*(1.0f+v);
    }
}
