// A depth-attention bank contains normalized residuals, contiguous per
// token. On a block boundary the partial slot becomes a permanent slot.
WM_KERNEL(wm_ik_push) {
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=x[i]*x[i];
    float gain=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[p.stride*p.width+i]=gain*x[i];
}

WM_KERNEL(wm_ik_depth) {
    WM_DEVICE const float *query=y+p.headsPerKV*p.width;
    float scores[9], peak=-3.4028234e38f;
    for (uint r=0;r<p.stride;r++) {
        float sum=0;
        for (uint j=lane;j<p.width;j+=WM_LANES) sum+=x[r*p.width+j]*query[j];
        scores[r]=wm_sum(sum)/sqrt(float(p.width));
        peak=fmax(peak,scores[r]);
    }
    float den=0;
    for (uint r=0;r<p.stride;r++) {
        scores[r]=exp(scores[r]-peak);
        den+=scores[r];
    }
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float sum=0;
        for (uint r=0;r<p.stride;r++) sum+=x[r*p.width+j]*(scores[r]/den);
        out[j]=sum;
    }
}

WM_KERNEL(wm_ik_join) {
    WM_DEVICE const float *v=row ? y : x;
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) ss+=v[i]*v[i];
    float gain=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[row*p.width+i]=gain*v[i];
}

WM_KERNEL(wm_ik_control) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i]=(1.f-tanh(wm_float(w[i])))*out[i]+tanh(y[i])*x[i];
}

// K/V on global layers use a per-head dynamic filter and static weights
// in lag order. Ordinary four-tap filters run from oldest to newest.
WM_KERNEL(wm_ik_conv) {
    WM_DEVICE float *ring=out+p.state;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        for (uint t=0;t<p.batch;t++) {
            uint pos=p.position+t;
            float raw=x[t*p.xStep+i], v=raw;
            for (uint lag=0;lag<4 && lag<=pos;lag++) {
                float tap=lag ? ring[((pos-lag)%3)*p.width+i] : raw;
                float k=p.stride ? y[lag*p.width+i]+wm_float(w[t*p.wStep+(i/p.stride)*4+lag]) : y[i*4+3-lag];
                v+=tap*k;
            }
            ring[(pos%3)*p.width+i]=raw;
            if (p.undo && t+1<p.batch) {
                for (uint j=0;j<3;j++)
                    ring[(t+1)*p.undo+j*p.width+i]=ring[j*p.width+i];
            }
            out[t*p.outStep+i]=v*(p.stride ? 1.f/3.f : 0.4472135954999579f);
        }
    }
}

// Q and relative states have learned scales. Global queries also grow
// logarithmically beyond 8192. Keys use L2 clipping, values use RMS.
WM_KERNEL(wm_ik_clip) {
    uint base=row*p.width;
    uint dst=wm_slot(p.position,p)*p.stride+base;
    float ss=0;
    for (uint j=lane;j<p.width;j+=WM_LANES) {
        float v=x[base+j];
        if (p.headsPerKV<2) v*=y[base+j];
        out[dst+j]=v;
        ss+=v*v;
    }
    ss=wm_sum(ss);
    float gain=p.headsPerKV==3 ? 1.f/sqrt(ss/float(p.width)+p.eps) :
        fmin(1.f,p.queryScale/(sqrt(ss)+1.e-6f));
    if (p.headsPerKV==1 && p.position>=8192)
        gain*=1.f+0.1f*log(float(p.position+1)/8192.f);
    for (uint j=lane;j<p.width;j+=WM_LANES) out[dst+j]*=gain;
}

// Add a learned relative-position bias to nearby keys. The sink has
// a zero value, so only the softmax denominator needs its probability.
WM_KERNEL(wm_ik_softmax) {
    uint n=wm_visible(p);
    WM_DEVICE float *scores=out+row*n;
    float peak=y[row];
    for (uint i=lane;i<n;i+=WM_LANES) {
        uint lag=n-1-i;
        float bias=0;
        if (lag<p.stride) {
            for (uint j=0;j<16;j++) bias+=x[row*16+j]*wm_float(w[j*p.stride+lag]);
        }
        scores[i]+=bias;
        peak=fmax(peak,scores[i]);
    }
    peak=wm_max(peak);
    float sum=0;
    for (uint i=lane;i<n;i+=WM_LANES) {
        scores[i]=exp(scores[i]-peak);
        sum+=scores[i];
    }
    sum=wm_sum(sum)+exp(y[row]-peak);
    for (uint i=lane;i<n;i+=WM_LANES) scores[i]/=sum;
}

// DSpark reads four depths of the target. Each attention layer and
// the recurrent head use a separate learned distribution over them.
WM_KERNEL(wm_ds_mix) {
    float weights[4],peak=-3.4028234e38f;
    for (uint j=0;j<4;j++) {
        weights[j]=wm_float(w[4*p.stride+j]);
        peak=fmax(peak,weights[j]);
    }
    float den=0;
    for (uint j=0;j<4;j++) {
        weights[j]=exp(weights[j]-peak);
        den+=weights[j];
    }
    float ss=0;
    for (uint i=lane;i<p.width;i+=WM_LANES) {
        float v=0;
        for (uint j=0;j<4;j++) v+=x[j*p.width+i]*weights[j];
        v/=den;
        out[i]=v;
        ss+=v*v;
    }
    float scale=1.f/sqrt(wm_sum(ss)/float(p.width)+p.eps);
    for (uint i=lane;i<p.width;i+=WM_LANES) out[i]*=scale*y[i];
}

WM_KERNEL(wm_ds_mask) {
    if (p.position==p.origin) return;
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) out[i]=y[i];
}

WM_KERNEL(wm_ds_context) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES) {
        out[i]=x[i];
        out[p.width+i]=y[(p.origin-1)*p.width+i];
    }
}

// Layout before the recurrent projection is [state, token, hidden, context].
// The previous step left its state in the second rank-sized segment.
WM_TOKEN_KERNEL(wm_ds_input) {
    uint rank=p.stride, id=p.iteration==1 ? p.token : uint(x[p.iteration-2]);
    for (uint i=row*WM_LANES+lane;i<rank;i+=p.groups*WM_LANES) {
        out[i]=p.iteration==1 ? 0.f : out[rank+i];
        out[rank+i]=id<p.elements/rank ? wm_read(w,id*rank+i,p.format,p.elements) : 0.f;
    }
    for (uint i=row*WM_LANES+lane;i<2*p.width;i+=p.groups*WM_LANES)
        out[2*rank+i]=y[2*p.width*p.iteration+i];
}

WM_KERNEL(wm_ds_gate) {
    uint r=p.width;
    for (uint i=row*WM_LANES+lane;i<r;i+=p.groups*WM_LANES) {
        float g=wm_sigmoid(x[i]+y[i]);
        out[r+i]=g*out[i]+(1.f-g)*tanh(x[r+i]+y[r+i]);
        out[i]=tanh(x[2*r+i]+y[2*r+i]);
    }
}

WM_KERNEL(wm_ds_add) {
    for (uint i=row*WM_LANES+lane;i<p.width;i+=p.groups*WM_LANES)
        out[i]+=y[i]+x[2*p.width*p.iteration+i];
}

WM_KERNEL(wm_ds_pick) {
    bool merge=p.headsPerKV!=0;
    uint winner=0xffffffu;
    float best=-3.4028234e38f;
    for (uint i=row*512+lane;i<p.width && (merge || i<row*512+512);i+=WM_LANES) {
        float v=merge ? x[2*i+1] : x[i];
        uint id=merge ? uint(x[2*i]) : i;
        if (v>best || (v==best && id<winner)) { best=v; winner=id; }
    }
    float peak=wm_max(best);
    float first=-wm_max(-float(best==peak ? winner : 0xffffffu));
    if (!lane) {
        if (merge) out[p.iteration-1]=first;
        else { out[2*row]=first; out[2*row+1]=peak; }
    }
}
