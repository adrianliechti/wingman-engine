// One SIMD group per row. Projection weights stay in their packed layout.
// For non-projection ops the fourth binding holds a float vector.
WM_INLINE float wm_sigmoid(float v) { return 1.0f/(1.0f+exp(-v)); }
WM_INLINE float wm_silu_f(float v) { return v*wm_sigmoid(v); }

WM_TOKEN_KERNEL(wm_embed4) {
    float scale=p.queryScale>0 ? p.queryScale : 1.0f;
    for (uint i=lane; i<p.width; i+=WM_LANES) {
        float v=p.headsPerKV && p.token>=p.headsPerKV ?
            y[(p.token-p.headsPerKV)*p.width+i] : wm_read(w,p.token*p.width+i,p.format,p.elements);
        out[row*p.width+i]=v*scale;
    }
}

WM_KERNEL(wm_rms) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    if (p.queryScale>0) scale*=p.queryScale;
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[start+i]=x[start+i]*scale*(p.headsPerKV==1 ? 1.0f :
            (p.headsPerKV==2 ? y[start+i] : 1.0f+y[start+i]));
}

WM_KERNEL(wm_silu) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=wm_silu_f(x[i]/float(p.stride));
}

WM_KERNEL(wm_mix_streams) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        float v=0;
        for (uint j=0;j<p.stride;j++) {
            uint k=j*p.width+i;
            v+=x[k]*wm_sigmoid(y[k]);
        }
        out[i]=v/float(p.stride);
    }
}

WM_KERNEL(wm_inject) {
    float gate=2.0f*wm_sigmoid(y[row]/float(p.stride));
    for (uint i=lane;i<p.width;i+=WM_ROW_THREADS) out[row*p.width+i]+=gate*x[i];
}

WM_KERNEL(wm_ple) {
    uint start=row*p.width;
    float dotp=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) dotp+=x[start+i]*y[start+i];
    dotp=wm_sum(dotp)/sqrt(float(p.width));
    float magnitude=sqrt(fmax(1e-6f,fabs(dotp)));
    float gate=wm_sigmoid(dotp<0 ? -magnitude : (dotp>0 ? magnitude : 0.0f));
    for (uint i=lane;i<p.width;i+=WM_LANES) out[start+i]=gate*wm_float(w[i]);
}

// Each lane advances the history for its own channels. The ring is
// separate from the output rows and survives partial prompt chunks.
WM_KERNEL(wm_conv) {
    WM_DEVICE float *history=out+p.state;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=32*WM_LANES) {
        for (uint t=0;t<p.batch;t++) {
            uint pos=p.position+t;
            float input=x[t*p.xStep+i];
            float v=input*y[4*i+3];
            for (uint j=1;j<=3 && j*p.stride<=pos;j++) {
                uint slot=(pos-j*p.stride)%(3*p.stride);
                v+=history[slot*p.width+i]*y[4*i+3-j];
            }
            history[(pos%(3*p.stride))*p.width+i]=input;
            if (p.undo && t+1<p.batch) {
                for (uint j=0;j<3*p.stride && j<=pos;j++) {
                    uint k=j*p.width+i;
                    history[(t+1)*p.undo+k]=history[k];
                }
            }
            out[t*p.outStep+i]=wm_silu_f(v);
        }
    }
}

#if defined(__CUDACC__) || defined(__METAL_VERSION__)
// Qwen's lexical convolution skips two rows between taps. Each of the
// three interleaved sequences owns disjoint ring slots. Only its first
// tile reads the old history and writes the final three samples. Later
// tiles can read all their inputs directly from x.
template<uint Stride>
WM_INLINE void wm_conv_strip(WM_DEVICE float *out, WM_DEVICE const float *x, float4 taps,
                             wm_params p, uint i, uint tile) {
    uint start=tile/Stride*(8*Stride)+tile%Stride;
    if (start>=p.batch) return;
    WM_DEVICE float *ring=out+p.state+i;
    float prev[3];
    #pragma unroll
    for (uint j=0;j<3;j++) {
        uint lag=(j+1)*Stride;
        prev[j]=tile>=Stride ? x[(start-lag)*p.xStep+i] : p.position+start>=lag ?
            ring[((p.position+start-lag)%(3*Stride))*p.width] : 0.0f;
    }
    #pragma unroll
    for (uint j=0;j<8;j++) {
#ifdef __METAL_VERSION__
        // Preserve the serial kernel's rounding after each tap.
        #pragma clang fp contract(off) reassociate(off)
#endif
        uint t=start+j*Stride;
        if (t>=p.batch) break;
        float raw=x[t*p.xStep+i];
#ifdef __CUDACC__
        float v=__fmul_rn(raw,taps.w);
        v=fmaf(prev[0],taps.z,v);
        v=fmaf(prev[1],taps.y,v);
        v=fmaf(prev[2],taps.x,v);
#else
        float v=raw*taps.w;
        v=fma(prev[0],taps.z,v);
        v=fma(prev[1],taps.y,v);
        v=fma(prev[2],taps.x,v);
#endif
        out[t*p.outStep+i]=wm_silu_f(v);
        prev[2]=prev[1]; prev[1]=prev[0]; prev[0]=raw;
    }
    if (tile<Stride) {
        uint last=start+(p.batch-1-start)/Stride*Stride;
        #pragma unroll
        for (uint j=0;j<3;j++) {
            uint t=last-j*Stride;
            ring[((p.position+t)%(3*Stride))*p.width]=x[t*p.xStep+i];
        }
    }
}
#endif

WM_KERNEL(wm_decay) {
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float t=x[i]+wm_float(w[i]);
        // Preserve the small negative tail where 1 + u rounds to one.
        float u=exp(-fabs(t));
        float tail=u<0.01f ? u*(1.0f-u*(0.5f-u/3.0f)) : log(1.0f+u);
        float softplus=fmax(t,0.0f)+tail;
        out[i]=exp(-exp(y[i])*softplus);
    }
}

WM_KERNEL(wm_l2) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)+1e-6f);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[start+i]=x[start+i]*scale;
}

#if defined(__CUDACC__) || defined(__METAL_VERSION__)
// Both scans have 128 key channels. Keep four FP32 lanes per output
// column in registers, sharing the same key and query across columns.
// The one-step Qwen scan shares Q/K heads and the three-step Mistral
// scan has separate keys, values and gates for each update.
template<int Steps,int Columns>
WM_INLINE void wm_scan128(WM_DEVICE float *out, WM_DEVICE const float *x,
                          WM_DEVICE const float *decays, WM_DEVICE const float *gates, wm_params p,
                          uint head, uint col, uint qdim, uint lane) {
    const uint dim=Steps==1 ? 128 : 64;
    const uint row=head*dim+col;
    const uint q=Steps==1 ? (head/p.headsPerKV)*128 : head*128;
    WM_DEVICE float *history=out+p.state+row*128+lane;
    float state[Columns][4];
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++)
            state[r][j]=p.position ? history[r*128+j*32] : 0.0f;
    // Expose the next token's independent loads while the current
    // column is reducing. The state updates still run in token order.
#ifdef __CUDACC__
    #pragma unroll 2
#endif
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
        float decay=decays[t*p.yStep+head];
        #pragma unroll
        for (int u=0;u<Steps;u++) {
            uint part=head*Steps+u;
            uint key=qdim+(Steps==1 ? q : part*128);
            uint target=qdim*(Steps+1)+part*dim+col;
            float beta=wm_sigmoid(gates[t*p.wStep+part]);
            float k[4];
            #pragma unroll
            for (int j=0;j<4;j++) k[j]=input[key+lane+j*32];
            #pragma unroll
            for (int r=0;r<Columns;r++) {
                float pred=0;
                #pragma unroll
                for (int j=0;j<4;j++) {
                    if (!u) state[r][j]*=decay;
                    pred+=state[r][j]*k[j];
                }
                float delta=(input[target+r]-wm_sum(pred))*beta;
                #pragma unroll
                for (int j=0;j<4;j++) state[r][j]+=delta*k[j];
            }
        }
        #pragma unroll
        for (int r=0;r<Columns;r++) {
            float v=0;
            #pragma unroll
            for (int j=0;j<4;j++) v+=state[r][j]*input[q+lane+j*32];
            v=wm_sum(v);
#ifdef __CUDACC__
            if (!lane) out[t*p.outStep+row+r]=v/sqrtf(128.f);
#else
            if (!lane) out[t*p.outStep+row+r]=v/sqrt(float(p.width));
#endif
        }
    }
    #pragma unroll
    for (int r=0;r<Columns;r++)
        #pragma unroll
        for (int j=0;j<4;j++) history[r*128+j*32]=state[r][j];
}
#endif

// One SIMD group advances one recurrent column across the whole chunk.
// The state fits in four floats per lane for Qwen4 (head dimension 128).
WM_KERNEL(wm_delta) {
    uint h=row/p.width;
    uint q=(h/p.headsPerKV)*p.width, k=p.stride+q;
    WM_DEVICE float *history=out+p.state+row*p.width;
    float state[256/WM_LANES];
    for (uint i=lane;i<p.width;i+=WM_LANES)
        state[i/WM_LANES]=p.position==0 ? 0.0f : history[i];
    for (uint t=0;t<p.batch;t++) {
        WM_DEVICE const float *input=x+t*p.xStep;
        float decay=y[t*p.yStep+h], memory=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) {
            state[i/WM_LANES]*=decay;
            memory+=state[i/WM_LANES]*input[k+i];
        }
        float beta=wm_sigmoid(wm_float(w[t*p.wStep+h]));
        float delta=(input[2*p.stride+row]-wm_sum(memory))*beta;
        float value=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) {
            state[i/WM_LANES]+=delta*input[k+i];
            if (p.undo && t+1<p.batch) history[(t+1)*p.undo+i]=state[i/WM_LANES];
            value+=state[i/WM_LANES]*input[q+i];
        }
        value=wm_sum(value);
        if (lane==0) out[t*p.outStep+row]=value/sqrt(float(p.width));
    }
    for (uint i=lane;i<p.width;i+=WM_LANES) history[i]=state[i/WM_LANES];
}

WM_KERNEL(wm_gated_rms) {
    uint start=row*p.width;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[start+i]*x[start+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[start+i]=x[start+i]*scale*wm_float(w[i])*wm_sigmoid(y[start+i]);
}

// Q and its sigmoid gate are interleaved by head. Only the first quarter
// of each Q/K head is rotary for Qwen4.
WM_INLINE void wm_rope_at(WM_DEVICE float *out, WM_DEVICE const float *x, WM_DEVICE const float *y,
                          wm_params p, uint row, uint lane, uint position, WM_DEVICE const uint *coords = nullptr) {
    // Layouts 1 and 2 are regular K and interleaved Q. The index
    // query (3) and pooled key (4) have half the regular head width.
    // Only completed blocks are queried. A partial block would race the
    // other positions writing the same pooled key in this dispatch.
    if (p.headsPerKV==4 && p.position%4!=3) return;
    uint src=row*p.width*(p.headsPerKV==2 ? 2 : 1);
    uint step=p.headsPerKV==4 ? p.position/4 : p.position;
    uint anglePos=p.headsPerKV==4 ? step*4 : position;
    uint dst=wm_slot(step,p)*p.stride+row*p.width;
    uint pairs=p.width/(p.headsPerKV>2 ? 4 : 8);
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[src+i]*x[src+i];
    float scale=1.0f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    // Muse has no learned Q/K gain, and applies RoPE to all or none of the head.
    if (p.queryScale>0) scale*=p.queryScale;
    if (p.headsPerKV==6) {
        for (uint i=lane;i<p.width;i+=WM_LANES) out[dst+i]=x[src+i]*scale;
        return;
    }
    // DFlash and Gemma use learned gains. Gemma's global layers
    // rotate a quarter of the pairs, keeping the full half-head distance.
    if (p.headsPerKV==5 || p.headsPerKV>=7) pairs=p.width/2;
    for (uint i=lane;i<pairs;i+=WM_LANES) {
        float a=x[src+i]*scale*(p.headsPerKV>=7 ? y[i] : p.headsPerKV==5 ? 1.0f : 1.0f+y[i]);
        float b=x[src+i+pairs]*scale*(p.headsPerKV>=7 ? y[i+pairs] : p.headsPerKV==5 ? 1.0f : 1.0f+y[i+pairs]);
        if (p.headsPerKV==8 && i>=pairs/4) {
            out[dst+i]=a;
            out[dst+i+pairs]=b;
            continue;
        }
        uint coordinate=p.mrope ? coords[3*anglePos+i%3] : anglePos;
        float angle=float(coordinate)*pow(p.theta,-float(i)/float(pairs));
        float cs=cos(angle),sn=sin(angle);
        out[dst+i]=a*cs-b*sn;
        out[dst+i+pairs]=a*sn+b*cs;
    }
    for (uint i=2*pairs+lane;i<p.width;i+=WM_LANES) out[dst+i]=x[src+i]*scale*(1.0f+y[i]);
}

WM_KERNEL(wm_rope4) {
    wm_rope_at(out,x,y,p,row,lane,p.position,w);
}

WM_KERNEL(wm_gate4) {
    for (uint i=lane;i<p.width;i+=WM_LANES)
        out[row*p.width+i]=x[row*p.width+i]*wm_sigmoid(y[(p.headsPerKV ? row : 2*row+1)*p.width+i]);
}

WM_KERNEL(wm_route) {
    // Rank by decreasing score, breaking ties by increasing expert id.
    // The previous winner bounds the next search without a list of picks.
    float sum=0, first=0, previous=0;
    uint last=0;
    for (uint i=0;i<p.stride;i++) {
        uint best=p.width;
        float peak=-3.4028234e38f;
        for (uint j=lane;j<p.width;j+=WM_LANES) {
            float score=x[j];
            if (i && (score>previous || (score==previous && j<=last))) continue;
            if (score>peak) { best=j; peak=score; }
        }
        previous=wm_max(peak);
        last=uint(-wm_max(-float(peak==previous ? best : p.width)));
        if (i==0) first=previous;
        float prob=exp(previous-first);
        if (lane==0) {
            out[2*i]=float(last);
            out[2*i+1]=prob;
        }
        sum+=prob;
    }
    if (lane==0) for (uint i=0;i<p.stride;i++) {
        out[2*i+1]/=sum;
        if (p.headsPerKV) out[2*i+1]*=y[uint(out[2*i])];
    }
}

WM_INLINE float wm_ink_gate(float g,float u) {
    return 4.f*tanh(g/4.f)*wm_sigmoid(g)*(25.f*tanh(u/25.f));
}

WM_INLINE float wm_expert_gate(float v,wm_params p) {
    return p.gelu ? wm_gelu_f(v) : wm_silu_f(v);
}

WM_KERNEL(wm_expert_in) {
    uint expert=uint(y[2*(row/p.stride)]);
    if (p.format==WM_EXPERT_NVFP4 || p.format==WM_MXFP8) {
        uint base=2*(expert*p.stride+row%p.stride)*p.width;
        float g=wm_sum(wm_dot(w,x,base,p,lane));
        float u=wm_sum(wm_dot(w,x,base+p.width,p,lane));
        if (!lane) out[row]=wm_ink_gate(g,u);
        return;
    }
    if (p.format==WM_MXFP4) {
        uint base=(expert*p.stride+row%p.stride)*p.width;
        float v=wm_sum(wm_dot(w,x,base,p,lane));
        if (!lane) {v=fmax(0.0f,16.0f*tanh(v/16.0f)); out[row]=v*v;}
        return;
    }
    uint base=(2*expert*p.stride+row%p.stride)*p.width;
    float g=wm_sum(wm_dot(w,x,base,p,lane));
    float u=wm_sum(wm_dot(w,x,base+p.stride*p.width,p,lane));
    if (lane==0) out[row]=wm_expert_gate(g,p)*u;
}

WM_KERNEL(wm_expert_out) {
    float sum=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        uint base=(uint(y[2*j])*p.stride+row)*p.width;
        float v=wm_dot(w,x+j*p.width,base,p,lane);
        sum+=v*y[2*j+1];
    }
    sum=wm_sum(sum);
    if (lane==0) out[row]=sum;
}

WM_KERNEL(wm_shared) {
    float gate=wm_sigmoid(wm_float(w[0]));
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=x[i]+gate*y[i];
}


// Each complete group of four keys contributes its mean, normalized and
// rotated at the group's first position. The partial tail is always visible.
WM_KERNEL(wm_pool) {
    // Only the recursive predictor rotates its partial sums. The target
    // uses the separate rollback state for the whole recurrent block.
    uint src=p.state, dst=p.state;
    if (p.headsPerKV) {
        src+=(p.position%4)*p.width;
        dst+=((p.position+p.batch)%4)*p.width;
    }
    // The last group also owns the state used by the next batch.
    uint first=row*4, end=row+1==p.groups ? p.batch : first+4;
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float v=p.position%4==0 ? 0.0f : out[src+i];
        for (uint t=first;t<end;t++) {
            if ((p.position+t)%4==0) v=0;
            v+=x[t*p.xStep+p.stride+i]*0.25f;
            if (p.undo && t+1<p.batch) out[p.state+(t+1)*p.undo+i]=v;
            out[t*p.outStep+i]=v;
        }
        if (end==p.batch) out[dst+i]=v;
    }
}

WM_KERNEL(wm_index_score) {
    uint complete=(p.position+1)/4;
    if (complete<=p.stride || row>=complete) return;
    float score=0;
    for (uint j=0;j<p.headsPerKV;j++) {
        float v=0;
        for (uint i=lane;i<p.width;i+=WM_LANES) v+=x[j*p.width+i]*y[row*p.width+i];
        score+=fmax(0.0f,wm_sum(v));
    }
    if (lane==0) out[row]=score/sqrt(float(p.width));
}

WM_KERNEL(wm_select_blocks) {
    uint count=(p.position+1)/4;
    if (count<=p.stride) {
        for (uint i=lane;i<=count;i+=WM_LANES) out[i]=1.0f;
        return;
    }
    // Nonnegative IEEE floats are ordered by their bits. Search for the
    // largest threshold with at least the requested number of groups.
    uint low=0,high=0x7f7fffff;
    while (low<high) {
        uint mid=low+(high-low+1)/2;
        float hits=0;
        for (uint i=lane;i<count;i+=WM_LANES) hits+=(x[i]>=wm_float(mid)) ? 1.0f : 0.0f;
        if (wm_sum(hits)>=float(p.stride)) low=mid;
        else high=mid-1;
    }
#if defined(__CUDACC__) || defined(__METAL_VERSION__)
    // Keep ties in chronological order. Each SIMD group ranks 32
    // candidates at a time, so no lane has to scan the full table.
    float cutoff=wm_float(low);
    uint greater=0;
    for (uint i=lane;i<count;i+=32) greater+=uint(x[i]>cutoff);
    uint remaining=p.stride-uint(wm_sum(float(greater)));
    for (uint base=0;base<count;base+=32) {
        uint i=base+lane;
        bool equal=i<count && x[i]==cutoff;
#if defined(__CUDACC__)
        uint bits=__ballot_sync(0xffffffff,equal);
        uint rank=__popc(bits&((1u<<lane)-1u));
        uint ties=__popc(bits);
#else
        uint rank=simd_prefix_exclusive_sum(uint(equal));
        uint ties=simd_sum(uint(equal));
#endif
        if (i<count) out[i]=x[i]>cutoff || (equal && rank<remaining) ? 1.0f : 0.0f;
        remaining-=min(remaining,ties);
    }
    if (!lane) out[count]=1.0f;
#else
    if (lane==0) {
        float cutoff=wm_float(low);
        uint remaining=p.stride;
        for (uint i=0;i<count;i++) {
            bool keep=x[i]>cutoff;
            out[i]=keep ? 1.0f : 0.0f;
            if (keep) remaining--;
        }
        for (uint i=0;i<count && remaining;i++) {
            if (x[i]==cutoff) { out[i]=1.0f; remaining--; }
        }
        out[count]=1.0f;
    }
#endif
}

// Preserve the pre-mixer streams or concatenate a selected target layer
// into a batched feature vector for a parallel draft model.
WM_KERNEL(wm_tap) {
    uint offset=p.position*p.stride+p.headsPerKV;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[offset+i]=x[i];
}

WM_KERNEL(wm_history) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=x[p.position*p.stride+i];
}
