// Exercise the full Qwen4 attention layout without a checkpoint. Running
// selection separately leaves the ordered list unavailable and gives a
// dense reference on the same GPU, including the ordinary softmax order.
#import "../internal/gpu/metal_darwin.m"
#include <math.h>
#include <sys/mman.h>

static unsigned seed = 7;
static unsigned next_word(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}

static id<MTLBuffer> buffer(WMMetal *m, size_t n, bool fill) {
    id<MTLBuffer> b = [m->device newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
    if (!b) {
        fprintf(stderr, "cannot allocate %zu test elements\n", n);
        exit(1);
    }
    if (fill) {
        float *data = b.contents;
        for (size_t i = 0; i < n; i++) data[i] = (float)(int32_t)next_word() * 0x1p-31f;
    }
    return b;
}

static id<MTLBuffer> cache(WMMetal *m, unsigned count, unsigned bits) {
    if (!bits) return buffer(m,count,true);
    unsigned words=count/32*(bits+1);
    id<MTLBuffer> b=buffer(m,words,false);
    float *values=b.contents;
    for (unsigned i=0;i<words;i+=bits+1) {
        values[i]=(1.f+(float)(next_word()%256)/256.f)/(1u<<(bits-1));
        for (unsigned j=1;j<=bits;j++) ((uint32_t *)values)[i+j]=next_word();
    }
    return b;
}

// Compare both index scores and masks before ranking overwrites them.
// Include partially filled key tiles, the budget transition, and ties.
static void compare_index(WMMetal *m, unsigned pos, unsigned n, bool individual) {
    @autoreleasepool {
        unsigned groups=(pos+n)/(individual ? 1 : 4), budget=individual ? 2048 : WM_QWEN_BUDGET/4;
        unsigned pitch=individual ? budget : groups+1;
        id<MTLBuffer> weights=buffer(m,n*4,true);
        id<MTLBuffer> queries=buffer(m,n*512,true), keys=buffer(m,groups*128,true);
        id<MTLBuffer> scores=buffer(m,n*groups,false), mask=buffer(m,n*pitch,false);
        wm_op ops[] = {
            {.kind=individual ? ATTENTION_MISTRAL_INDEX : ATTENTION_INDEX_SCORE, .groups=1, .out=scores, .x=queries, .y=keys, .weight=weights,
             .params={.width=128, .stride=budget, .headsPerKV=4, .xStep=512, .wStep=4, .outStep=groups}},
            {.kind=individual ? ATTENTION_MISTRAL_SELECT : ATTENTION_SELECT_BLOCKS, .groups=1, .out=mask, .x=scores, .y=keys, .weight=queries,
             .params={.width=groups, .stride=budget, .outStep=pitch, .xStep=groups}}
        };
        float *ref=malloc(scores.length+mask.length);
        if (!ref) exit(1);
        unsigned flags=m->flags;
        int ids[64]={0};
        char error[WM_ERROR_SIZE]={0};
        for (unsigned trial=0;trial<(n==64 ? 4 : 3);trial++) {
            // The last two cases exercise repeated scores across the cutoff
            // and the all-zero row, where the earliest positions must win.
            if (trial==3) {
                float *k=keys.contents;
                for (unsigned i=128;i<groups*128;i++) k[i]=k[i%128]+1.e-6f*k[i];
                memset(queries.contents,0,512*sizeof(float));
            } else if (trial) for (unsigned i=0;i<n*groups;i++)
                ((float *)scores.contents)[i]=trial==1 ? (float)(i%7)-(individual ? 3.f : 0.f) : (i%2 ? 0.f : -0.f);
            for (unsigned fast=0;fast<2;fast++) {
                m->flags=fast ? flags : flags & ~WM_ATTN;
                unsigned skip=trial==1 || trial==2;
                if (!skip) memset(scores.contents,0,scores.length);
                memset(mask.contents,0,mask.length);
                if (wm_run(m,ops+skip,2-skip,ids,n,pos,NULL,0,error)) {
                    fprintf(stderr,"index execution failed: %s\n",error);
                    exit(1);
                }
                if (!fast) {
                    memcpy(ref,scores.contents,scores.length);
                    memcpy(ref+n*groups,mask.contents,mask.length);
                // The matrix path uses approximate scores away from the
                // cutoff. The selected mask must always match exactly.
                } else if (((n<64 || skip) && memcmp(ref,scores.contents,scores.length)) ||
                           memcmp(ref+n*groups,mask.contents,mask.length)) {
                    fprintf(stderr,"index mismatch at position %u, batch %u, trial %u, individual %d\n",pos,n,trial,individual);
                    exit(1);
                }
            }
        }
        free(ref);
        [weights release]; [queries release]; [keys release]; [scores release]; [mask release];
    }
}

static void compare(WMMetal *m, unsigned pos, unsigned n, unsigned bits) {
    @autoreleasepool {
        const unsigned heads = 16, width = 256, kv = 512, hidden = heads*width;
        unsigned limit = pos+n, groups = (limit+3)/4, pitch = heads*limit;
        id<MTLBuffer> q = buffer(m, n*hidden, true), k = cache(m, limit*kv, bits);
        id<MTLBuffer> v = cache(m, limit*kv, bits), out = buffer(m, n*hidden, false);
        id<MTLBuffer> ranks = buffer(m, n*groups, false), mask = buffer(m, n*(groups+1), false);
        id<MTLBuffer> scores = buffer(m, n*pitch, false);
        // A small score range creates many ties at the cutoff.
        float *values = ranks.contents;
        for (unsigned i = 0; i < n*groups; i++) values[i] = (float)(next_word()%301)/301;
        // Fill a single column of the compact mask, leaving the others
        // empty except for the partial block at the end of each row.
        if (pos==16384) {
            for (unsigned i=0;i<n*groups;i++) values[i]=(i%groups)%8==7 ? 1.f : 0.f;
        }
        wm_op ops[] = {
            {.kind=ATTENTION_SELECT_BLOCKS, .groups=1, .out=mask, .x=ranks, .y=q, .weight=q,
             .params={.width=groups, .stride=512, .outStep=groups+1, .xStep=groups}},
            {.kind=ATTENTION_SCORE, .groups=heads, .out=scores, .x=q, .y=k, .weight=mask,
             .params={.width=width, .stride=kv, .headsPerKV=8, .indexed=WM_BLOCK_MASK,
                      .xStep=hidden, .outStep=pitch, .wStep=groups+1}},
            {.kind=ATTENTION_SOFTMAX, .groups=heads, .out=scores, .x=scores, .y=q, .weight=q,
             .params={.width=width, .xStep=pitch, .outStep=pitch}},
            {.kind=ATTENTION_MIX, .groups=hidden, .out=out, .x=scores, .y=v, .weight=q,
             .params={.width=width, .stride=kv, .headsPerKV=8, .xStep=pitch, .outStep=hidden}}
        };
        ops[1].params.kvBits = ops[3].params.kvBits = bits;
        int ids[64] = {0};
        char error[WM_ERROR_SIZE] = {0};
        size_t bytes = n*hidden*sizeof(float);
        float *ref = malloc(bytes);
        if (!ref) exit(1);
        unsigned flags = m->flags;
        if (n < 8) m->flags &= ~WM_ATTN;
        // A ring that fits the entire history has the same physical
        // offsets. It forces the reference to unpack one head at a time,
        // even on the early prompt rows that now use grouped attention.
        if (bits) ops[1].params.slots = ops[3].params.slots = limit;
        if (wm_run(m, ops, 1, ids, n, pos, NULL, 0, error) ||
            wm_run(m, ops+1, 3, ids, n, pos, ref, bytes, error)) {
            fprintf(stderr, "reference attention failed: %s\n", error);
            exit(1);
        }
        ops[1].params.slots = ops[3].params.slots = 0;
        m->flags = flags;
        unsigned compactPitch = wm_prompt_pitch(m, ops, 4);
        if (wm_qwen_pitch(ops, 4, 1) != heads*WM_QWEN_COMPACT ||
            wm_qwen_pitch(ops+1, 3, 1) || wm_qwen_pitch(ops, 3, 1)) {
            fprintf(stderr, "incorrect score storage for full or incomplete attention\n");
            exit(1);
        }
        if (bits && wm_qwen_pitch(ops, 4, 0)) exit(1);
        ops[3].params.kvBits = bits == 8 ? 4 : 8;
        if (wm_qwen_pitch(ops, 4, 1)) exit(1);
        ops[3].params.kvBits = bits;
        if ((flags & WM_ATTN) && m->pipeline[ATTENTION_SCORE_BLOCKS] && !compactPitch) exit(1);
        if (compactPitch && pos >= 2*WM_QWEN_BUDGET && n >= 16) {
            if (compactPitch != heads*WM_QWEN_COMPACT) exit(1);
            [scores release];
            scores = buffer(m, n*compactPitch, false);
            ops[1].out = ops[2].out = ops[2].x = ops[3].x = scores;
        }
        // A short context can omit the learned indexer entirely.
        bool unmasked = bits && n >= 8 && limit <= WM_QWEN_BUDGET;
        for (int skip = 0; skip <= unmasked; skip++) {
            if (skip) ops[1].params.indexed = 0;
            memset(out.contents, 0xff, bytes);
            if (wm_run(m, ops+skip, 4-skip, ids, n, pos, NULL, 0, error)) {
                fprintf(stderr, "attention failed: %s\n", error);
                exit(1);
            }
            float *got = out.contents;
            for (unsigned i = 0; i < n*hidden; i++) {
                if (!(fabsf(got[i]-ref[i]) < 1e-6f)) {
                    fprintf(stderr, "attention position %u batch %u KV bits %u indexed %u index %u got %g want %g\n",
                            pos, n, bits, ops[1].params.indexed, i, got[i], ref[i]);
                    exit(1);
                }
            }
        }
        free(ref);
        [q release]; [k release]; [v release]; [out release];
        [ranks release]; [mask release]; [scores release];
    }
}

// Two groups of eight queries read one shared key and value per position.
// The first partial batch straddles the point where selection starts.
static void selected_attention(WMMetal *m, unsigned pos, unsigned n, unsigned bits) {
    @autoreleasepool {
        const unsigned heads=16, width=256, hidden=heads*width, window=2048;
        unsigned limit=pos+n, pitch=heads*window;
        id<MTLBuffer> q=buffer(m,n*hidden,true), k=cache(m,limit*width,bits);
        id<MTLBuffer> v=cache(m,limit*width,bits), out=buffer(m,n*hidden,false);
        id<MTLBuffer> list=buffer(m,n*window,false), scores=buffer(m,n*pitch,false);
        float *selected=list.contents;
        for (unsigned t=0;t<n;t++) for (unsigned i=0;i<window;i++)
            selected[t*window+i]=floor((double)i*(pos+t+1)/window);
        wm_op ops[]={
            {.kind=ATTENTION_SCORE, .groups=heads, .out=scores, .x=q, .y=k, .weight=list,
             .params={.width=width, .stride=width, .headsPerKV=heads, .indexed=WM_SELECTED_KEYS,
                      .kvBits=bits, .window=window, .xStep=hidden, .outStep=pitch, .wStep=window}},
            {.kind=ATTENTION_SOFTMAX, .groups=heads, .out=scores, .x=scores, .y=q, .weight=q,
             .params={.width=width, .window=window, .xStep=pitch, .outStep=pitch}},
            {.kind=ATTENTION_MIX, .groups=hidden, .out=out, .x=scores, .y=v, .weight=list,
             .params={.width=width, .stride=width, .headsPerKV=heads, .indexed=WM_SELECTED_KEYS,
                      .kvBits=bits, .window=window, .xStep=pitch, .outStep=hidden, .wStep=window}}
        };
        int ids[64]={0};
        char error[WM_ERROR_SIZE]={0};
        unsigned flags=m->flags;
        float *ref=malloc(out.length);
        if (!ref) exit(1);
        m->flags &= ~WM_ATTN;
        if (wm_run(m,ops,3,ids,n,pos,ref,out.length,error)) {
            fprintf(stderr,"selected attention reference failed: %s\n",error);
            exit(1);
        }
        m->flags=flags;
        memset(out.contents,0xff,out.length);
        if (wm_run(m,ops,3,ids,n,pos,NULL,0,error) || memcmp(ref,out.contents,out.length)) {
            fprintf(stderr,"selected attention mismatch at %u, batch %u, bits %u: %s\n",pos,n,bits,error);
            exit(1);
        }
        free(ref);
        [q release]; [k release]; [v release]; [out release]; [list release]; [scores release];
    }
}

// Compare one full attention pass to the same prompt with only a few
// rows of score storage. An odd batch leaves a short final slice.
static void sliced_attention(WMMetal *m, unsigned window, unsigned rows) {
    @autoreleasepool {
        if (!(m->flags & WM_ATTN) || !m->pipeline[ATTENTION_SCORE_MM]) return;
        const unsigned n=67, pos=523, heads=16, width=128, hidden=heads*width;
        unsigned pitch=(pos+n)*heads, slots=window ? window+n : 0;
        unsigned cacheRows=slots ? slots : pos+n;
        id<MTLBuffer> input=buffer(m,hidden*n,true), output=buffer(m,hidden*n,false);
        id<MTLBuffer> keys=buffer(m,cacheRows*width,true), values=buffer(m,cacheRows*width,true);
        id<MTLBuffer> full=buffer(m,n*pitch,false);
        id<MTLBuffer> small=buffer(m,rows*(window ? heads*window : pitch),false);
        wm_op ops[]={
            {.kind=ATTENTION_SCORE, .groups=heads, .out=full, .x=input, .y=keys, .weight=input,
             .params={.width=width,.xStep=hidden,.outStep=pitch,.stride=width,.headsPerKV=heads,
                      .window=window,.slots=slots}},
            {.kind=ATTENTION_SOFTMAX, .groups=heads, .out=full, .x=full, .y=input, .weight=input,
             .params={.width=width,.xStep=pitch,.outStep=pitch,.window=window}},
            {.kind=ATTENTION_MIX, .groups=hidden, .out=output, .x=full, .y=values, .weight=input,
             .params={.width=width,.xStep=pitch,.outStep=hidden,.stride=width,.headsPerKV=heads,
                      .window=window,.slots=slots}}
        };
        int ids[67]={0};
        char error[WM_ERROR_SIZE]={0};
        size_t bytes=n*hidden*sizeof(float);
        float *ref=malloc(bytes);
        if (wm_fused_prompt_limit(m,ops,3)!=pos+n || wm_fused_prompt_limit(m,ops,2)) exit(1);
        ops[2].params.verify=1;
        if (wm_fused_prompt_limit(m,ops,3)) exit(1);
        ops[2].params.verify=0;
        // Force the original softmax and value kernels. Both head
        // divisors address the same single KV head.
        ops[1].params.width=0;
        ops[2].params.headsPerKV=32;
        if (wm_run(m,ops,3,ids,n,pos,ref,bytes,error)) {
            fprintf(stderr,"dense attention reference failed: %s\n",error);
            exit(1);
        }
        ops[1].params.width=width;
        ops[2].params.headsPerKV=heads;
        memset(output.contents,0,bytes);
        if (wm_run(m,ops,3,ids,n,pos,NULL,0,error) || memcmp(ref,output.contents,bytes)) {
            fprintf(stderr,"prompt attention differs (window %u) %s\n",window,error);
            exit(1);
        }
        memset(output.contents,0,bytes);
        ops[0].out=ops[1].x=ops[1].out=ops[2].x=small;
        if (wm_run(m,ops,3,ids,n,pos,NULL,0,error) || memcmp(ref,output.contents,bytes)) {
            fprintf(stderr,"sliced attention differs (window %u, rows %u) %s\n",window,rows,error);
            exit(1);
        }
        printf("sliced attention window=%u rows=%u passes\n",window,rows);
        // One KV head serves all 16 queries here. Setting the divisor
        // to 32 forces the previous kernels with the same head mapping.
        ops[0].out=ops[1].x=ops[1].out=ops[2].x=full;
        for (unsigned batch=1;batch<=16;batch*=2) {
            for (int i=0;i<3;i++) ops[i].params.verify=batch>1;
            size_t size=batch*hidden*sizeof(float);
            ops[0].params.headsPerKV=ops[2].params.headsPerKV=32;
            if (wm_run(m,ops,3,ids,batch,pos,ref,size,error)) exit(1);
            memset(output.contents,0,size);
            ops[0].params.headsPerKV=ops[2].params.headsPerKV=heads;
            if (wm_run(m,ops,3,ids,batch,pos,NULL,0,error) || memcmp(ref,output.contents,size)) {
                fprintf(stderr,"Muse attention differs (window %u, batch %u) %s\n",window,batch,error);
                exit(1);
            }
        }
        if (window) {
            // Voxtral Realtime has several distinct KV heads. Cross the
            // end of its causal ring with single and batched queries.
            wm_op causal[]={ops[0],ops[1],ops[2]};
            for (int j=0;j<3;j++) causal[j].params.verify=0;
            for (int j=0;j<=2;j+=2) {
                causal[j].params.headsPerKV=4;
                causal[j].params.stride=hidden/4;
                causal[j].y=buffer(m,cacheRows*hidden/4,true);
            }
            unsigned flags=m->flags;
            for (unsigned batch=1;batch<=8;batch*=2) {
                size_t size=batch*hidden*sizeof(float);
                m->flags=flags & ~WM_ATTN;
                if (wm_run(m,causal,3,ids,batch,3*slots-2,ref,size,error)) exit(1);
                m->flags=flags;
                memset(output.contents,0,size);
                if (wm_run(m,causal,3,ids,batch,3*slots-2,NULL,0,error)) exit(1);
                float *got=output.contents;
                for (unsigned i=0;i<batch*hidden;i++) {
                    if (!(fabsf(got[i]-ref[i])<1e-6f)) {
                        fprintf(stderr,"Voxtral attention differs (batch %u, index %u)\n",batch,i);
                        exit(1);
                    }
                }
            }
            // A single KV head serves all four masked DFlash queries.
            // A divisor of eight forces the generic score and grouped mix.
            wm_op mask[]={ops[0],ops[1],ops[2]};
            mask[0].groups=mask[1].groups=4;
            mask[2].groups=4*width;
            for (int j=0;j<3;j++) {
                mask[j].params.bidirectional=1;
                mask[j].params.verify=0;
            }
            for (unsigned batch=2;batch<=16;batch*=2) {
                size_t size=batch*hidden*sizeof(float);
                mask[0].params.headsPerKV=mask[2].params.headsPerKV=8;
                memset(output.contents,0,size);
                if (wm_run(m,mask,3,ids,batch,pos,ref,size,error)) exit(1);
                memset(output.contents,0,size);
                mask[0].params.headsPerKV=mask[2].params.headsPerKV=4;
                if (wm_run(m,mask,3,ids,batch,pos,NULL,0,error) || memcmp(ref,output.contents,size)) {
                    fprintf(stderr,"DFlash masked attention differs (batch %u) %s\n",batch,error);
                    exit(1);
                }
            }
        }
        // Verify all siblings at once, then compact a non-contiguous
        // path and compare every retained row with a fresh linear run.
        const unsigned char parent[]={0,0,0,2,2,1,4,6,5,8,7,10,9,11,13,14};
        const unsigned char path[]={0,2,4,6,7,10,11,13,14,15};
        id<MTLBuffer> rotated=buffer(m,hidden*sizeof(parent),false);
        wm_op branch[]={
            {.kind=ATTENTION_ROPE, .groups=heads, .out=rotated, .x=input, .y=input, .weight=input,
             .params={.width=width,.xStep=hidden,.outStep=hidden,.headsPerKV=5,.theta=10000,.eps=1e-5,.verify=1}},
            ops[0],ops[1],ops[2]
        };
        branch[1].x=rotated;
        unsigned anchor=window ? slots*3-4 : pos;
        for (unsigned bits=0;bits<=8;bits+=4) {
            selected_attention(m,2044,13,bits);
            selected_attention(m,8101,32,bits);
            selected_attention(m,131071,1,bits);
            wm_op writes[]={
                {.kind=PROJECTION_DENSE, .out=values, .params={.stride=width,.slots=slots}},
                {.kind=ATTENTION_ROPE, .out=keys, .params={.stride=width,.slots=slots}}
            };
            if (bits) {
                // Pack the physical rows in their existing order.
                int *zero=calloc(cacheRows,sizeof(int));
                for (int i=0;i<2;i++) {
                    wm_op *pack=&writes[i];
                    pack->kind=KV_PACK;
                    pack->groups=width/32;
                    pack->params.kvBits=bits;
                    pack->params.width=32;
                    pack->params.xStep=width;
                    pack->x=pack->y=pack->weight=pack->out;
                    pack->out=buffer(m,cacheRows*wm_kv_stride(pack),false);
                }
                if (wm_run(m,writes,2,zero,cacheRows,0,NULL,0,error)) exit(1);
                free(zero);
            }
            branch[1].y=writes[1].out;
            branch[3].y=writes[0].out;
            branch[1].params.kvBits=branch[3].params.kvBits=bits;
            if (wm_verify_tree(m,branch,4,ids,sizeof(parent),anchor,parent,ref,hidden*sizeof(parent)*sizeof(float),error)) {
                fprintf(stderr,"tree verification failed %s\n",error);
                exit(1);
            }
            if (wm_keep_path(m,writes,2,anchor,path,sizeof(path))) exit(1);
            float *q=input.contents;
            for (unsigned i=1;i<sizeof(path);i++) memcpy(q+i*hidden,q+path[i]*hidden,hidden*sizeof(float));
            if (wm_run(m,branch,4,ids,sizeof(path),anchor,NULL,0,error)) exit(1);
            for (unsigned i=0;i<sizeof(path);i++) {
                if (memcmp((float *)output.contents+i*hidden,ref+path[i]*hidden,hidden*sizeof(float))) {
                    fprintf(stderr,"Muse tree mismatch at row %u, window %u, KV %u\n",i,window,bits);
                    exit(1);
                }
            }
            if (bits) for (int i=0;i<2;i++) wm_release(writes[i].out);
        }
        [rotated release];
        free(ref);
        [input release]; [output release]; [keys release]; [values release];
        [full release]; [small release];
    }
}

static id<MTLBuffer> muse_matrix(WMMetal *m, unsigned format, unsigned elements) {
    unsigned words=elements/8;
    id<MTLBuffer> w=buffer(m,words+elements/64+1,false);
    unsigned *data=w.contents;
    for (unsigned i=0;i<words;i++) data[i]=next_word();
    if (format==WM_FRACTIONAL) {
        // FP16 scale and signed offset for every 256 weights.
        for (unsigned i=0;i<elements/256;i++) data[words+i]=0xc7801800u+(next_word()&255);
    } else {
        for (unsigned i=0;i<elements/64;i++) data[words+i]=0x39393939u+(next_word()&0x03030303u);
        ((float *)w.contents)[words+elements/64]=0.005f;
    }
    return w;
}

// Compare the two-tile MLP with the same stages separated by a submit.
// Distinct widths catch swapped gate and down strides.
static void muse_mlp(WMMetal *m, unsigned format, unsigned n) {
    @autoreleasepool {
        const unsigned h=4096, f=4160;
        id<MTLBuffer> x=buffer(m,n*h,true), out=buffer(m,n*h,false);
        id<MTLBuffer> ff=buffer(m,n*f,false), up=buffer(m,n*f,false);
        id<MTLBuffer> a=muse_matrix(m,format,h*f), b=muse_matrix(m,format,h*f);
        wm_params p={.width=h,.format=format,.elements=h*f,.xStep=h,.outStep=f,.kvBits=32};
        wm_op ops[]={
            {.kind=PROJECTION_DENSE,.groups=f,.out=ff,.x=x,.y=x,.weight=a,.params=p},
            {.kind=PROJECTION_DENSE,.groups=f,.out=up,.x=x,.y=x,.weight=b,.params=p},
            {.kind=ACTIVATION_GATE,.groups=f/32,.out=ff,.x=ff,.y=up,.weight=x,
             .params={.width=f,.xStep=f,.yStep=f,.outStep=f}},
            {.kind=PROJECTION_DENSE,.groups=h,.out=out,.x=ff,.y=x,.weight=a,
             .params={.width=f,.format=format,.elements=h*f,.xStep=f,.outStep=h,.kvBits=32}}
        };
        char error[WM_ERROR_SIZE]={0};
        int tokens[128]={0};
        size_t bytes=n*h*sizeof(float);
        float *ref=malloc(bytes);
        if (wm_run(m,ops,3,tokens,n,0,NULL,0,error) ||
            wm_run(m,ops+3,1,tokens,n,0,ref,bytes,error)) {
            fprintf(stderr,"Muse MLP reference failed: %s\n",error);
            exit(1);
        }
        memset(out.contents,0,bytes);
        memset(ff.contents,0,n*f*sizeof(float));
        wm_metal_reset_stats(m);
        if (wm_run(m,ops,4,tokens,n,0,NULL,0,error) || memcmp(ref,out.contents,bytes)) {
            fprintf(stderr,"Muse MLP format %u differs: %s\n",format,error);
            exit(1);
        }
        int base=format==WM_NVFP4 ? PROJECTION_DENSE_NVFP4 : PROJECTION_DENSE_FRACTIONAL;
        int pair=format==WM_NVFP4 ? ACTIVATION_GATE_NVFP4 : ACTIVATION_GATE_FRACTIONAL;
        wm_metal_stats stats=wm_metal_reset_stats(m);
        if (wm_wide_tile(m,base) && wm_wide_tile(m,pair) && stats.dispatches!=3) {
            fprintf(stderr,"Muse MLP format %u expected 3 dispatches, got %u\n",format,stats.dispatches);
            exit(1);
        }
        free(ref);
        [x release]; [out release]; [ff release]; [up release]; [a release]; [b release];
    }
}

// Compare narrow cache writes with the same rows of a wider projection.
// Exercise single-token decode and both DFlash verification tile heights.
static void narrow_projection(WMMetal *m, unsigned format) {
    @autoreleasepool {
        enum { width=4096, rows=8256, kv=256, slots=23, pos=45 };
        id<MTLBuffer> x=buffer(m,16*width,true), w=muse_matrix(m,format,width*rows);
        id<MTLBuffer> ref=buffer(m,16*rows,false), out=buffer(m,slots*kv,false);
        char error[WM_ERROR_SIZE]={0};
        int tokens[16]={0};
        const unsigned batches[]={1,8,16};
        for (unsigned i=0;i<sizeof(batches)/sizeof(*batches);i++) {
            unsigned n=batches[i];
            wm_op op={.kind=PROJECTION_DENSE, .groups=rows, .out=ref, .x=x, .y=x, .weight=w,
                      .params={.width=width, .format=format, .elements=width*rows,
                               .xStep=width, .outStep=rows, .verify=n>1}};
            if (wm_run(m,&op,1,tokens,n,pos,NULL,0,error)) exit(1);
            op.groups=kv;
            op.out=out;
            op.params.outStep=0;
            op.params.stride=kv;
            op.params.slots=slots;
            memset(out.contents,0,slots*kv*sizeof(float));
            if (wm_run(m,&op,1,tokens,n,pos,NULL,0,error)) exit(1);
            for (unsigned t=0;t<n;t++) {
                float *a=(float *)ref.contents+t*rows, *b=(float *)out.contents+((pos+t)%slots)*kv;
                if (memcmp(a,b,kv*sizeof(float))) {
                    fprintf(stderr,"narrow projection differs for format %u, batch %u, token %u\n",format,n,t);
                    exit(1);
                }
            }
        }
        [x release]; [w release]; [ref release]; [out release];
    }
}

// Check complete and partial 64- and 128-row tiles against the FP32 projection,
// including a value-cache write that wraps across the end of the ring.
static void projection(WMMetal *m, unsigned format, unsigned n, bool ring) {
    @autoreleasepool {
        const unsigned width=512, rows=n>=96 ? 4096 : 512, elements=width*rows;
        unsigned slots=ring ? n+7 : n, count=slots*rows;
        id<MTLBuffer> x=buffer(m,n*width,true), w=muse_matrix(m,format,elements);
        id<MTLBuffer> out=buffer(m,count,false), ref=buffer(m,count,false);
        wm_op op={.kind=PROJECTION_DENSE, .groups=rows, .out=ref, .x=x, .y=x, .weight=w,
                  .params={.width=width, .format=format, .elements=elements,
                           .stride=ring ? rows : 0, .xStep=width, .outStep=ring ? 0 : rows,
                           .slots=ring ? slots : 0, .kvBits=8}};
        char error[WM_ERROR_SIZE]={0};
        int tokens[128]={0};
        memset(ref.contents,0,count*sizeof(float));
        memset(out.contents,0,count*sizeof(float));
        for (unsigned pass=0;pass<2;pass++) {
            if (pass) { op.out=out; op.params.kvBits=32; }
            if (wm_run(m,&op,1,tokens,n,23,NULL,0,error)) {
                fprintf(stderr,"projection failed: %s\n",error);
                exit(1);
            }
        }
        if (!ring) {
            // A linear stride forces the generic scatter kernel to
            // process exactly the same inputs with the old K tile.
            id<MTLBuffer> scatter=buffer(m,count,false);
            op.out=scatter;
            op.params.stride=rows;
            op.params.outStep=0;
            if (wm_run(m,&op,1,tokens,n,0,NULL,0,error) ||
                memcmp(scatter.contents,out.contents,count*sizeof(float))) {
                fprintf(stderr,"format %u projection differs for %u rows: %s\n",format,n,error);
                exit(1);
            }
            [scatter release];
        }
        float *a=ref.contents, *b=out.contents;
        double diff=0, norm=0;
        for (unsigned i=0;i<count;i++) {
            double d=a[i]-b[i];
            diff+=d*d;
            norm+=(double)a[i]*a[i];
        }
        if (!(norm>0 && sqrt(diff/norm)<0.001)) {
            fprintf(stderr,"projection format %u batch %u relative error %.8g\n",format,n,sqrt(diff/norm));
            exit(1);
        }
        [x release]; [w release]; [out release]; [ref release];
    }
}

static void normalization(WMMetal *m, unsigned width, unsigned groups) {
    @autoreleasepool {
        enum { batch=9 };
        const unsigned pitch=width*groups, count=pitch*batch;
        id<MTLBuffer> input=buffer(m,count,true), gain=buffer(m,pitch,true);
        id<MTLBuffer> out=buffer(m,count,false), ref=buffer(m,count,false);
        id<MTLComputePipelineState> wide=m->pipeline[NORMALIZATION_RMS_WIDE];
        int tokens[batch]={0};
        char error[WM_ERROR_SIZE]={0};
        wm_op op={.kind=NORMALIZATION_RMS, .groups=groups, .y=gain, .weight=gain,
                  .params={.width=width, .xStep=pitch, .outStep=pitch, .eps=1e-6f}};
        for (unsigned mode=0;mode<=2;mode++) {
            op.params.headsPerKV=mode;
            // Exercise the in-place update used around Muse residuals.
            for (unsigned pass=0;pass<2;pass++) {
                m->pipeline[NORMALIZATION_RMS_WIDE]=pass ? wide : nil;
                memcpy(out.contents,input.contents,count*sizeof(float));
                op.x=out;
                op.out=pass ? out : ref;
                if (wm_run(m,&op,1,tokens,batch,11,NULL,0,error)) {
                    fprintf(stderr,"normalization failed %s\n",error);
                    exit(1);
                }
            }
            float *a=ref.contents, *b=out.contents;
            for (unsigned i=0;i<count;i++) {
                if (!(fabsf(a[i]-b[i])<2e-6f)) {
                    fprintf(stderr,"normalization width %u mode %u at %u got %g expected %g\n",
                            width,mode,i,b[i],a[i]);
                    exit(1);
                }
            }
        }
        [input release]; [gain release]; [out release]; [ref release];
    }
}

// A full tile followed by a partial tile. Compare with the ordinary
// projection and mixer submitted as two separate command buffers.
static void project_streams(WMMetal *m) {
    @autoreleasepool {
        enum { n=91, width=256, rows=8192, hidden=2048, elements=rows*width, words=elements/8 };
        id<MTLBuffer> x=buffer(m,n*width,true), norm=buffer(m,n*rows,true);
        id<MTLBuffer> w=buffer(m,words+elements/32,false), high=buffer(m,n*rows,false);
        id<MTLBuffer> ref=buffer(m,n*hidden,false), out=buffer(m,n*hidden,false);
        unsigned *data=w.contents;
        for (unsigned i=0;i<words;i++) data[i]=next_word();
        for (unsigned i=0;i<elements/32;i++) data[words+i]=0xbe003c80u+(next_word()&127);
        wm_op ops[]={
            {.kind=PROJECTION_DENSE,.groups=rows,.out=high,.x=x,.y=x,.weight=w,
             .params={.width=width,.format=4,.elements=elements,.xStep=width,.outStep=rows}},
            {.kind=RESIDUAL_STREAMS_MIX,.groups=hidden/32,.out=ref,.x=norm,.y=high,.weight=w,
             .params={.width=hidden,.stride=4,.outStep=hidden,.xStep=rows,.yStep=rows}}
        };
        char error[WM_ERROR_SIZE]={0};
        int ids[n]={0};
        for (int i=0;i<2;i++) {
            if (wm_run(m,ops+i,1,ids,n,5,NULL,0,error)) {
                fprintf(stderr,"separate stream projection failed %s\n",error);
                exit(1);
            }
        }
        ops[1].out=out;
        if (!wm_can_project_streams(ops,2) || wm_run(m,ops,2,ids,n,5,NULL,0,error) ||
            memcmp(out.contents,ref.contents,out.length)) {
            fprintf(stderr,"fused stream projection differs %s\n",error);
            exit(1);
        }
        [x release]; [norm release]; [w release]; [high release]; [ref release]; [out release];
    }
}

// The lexical convolution uses three interleaved sequences. Compare
// every output and all nine ring entries through irregular chunk ends.
static void convolution(WMMetal *m) {
    @autoreleasepool {
        enum { width=1155, rows=47, state=width*rows, count=state+9*width };
        id<MTLBuffer> x=buffer(m,state,true), taps=buffer(m,4*width,true);
        id<MTLBuffer> out=buffer(m,count,true), ref=buffer(m,count,false);
        memcpy(ref.contents,out.contents,out.length);
        wm_op op={.kind=CONVOLUTION_CAUSAL,.groups=32,.x=x,.y=taps,.weight=taps,
                  .params={.width=width,.stride=3,.xStep=width,.outStep=width,.state=state}};
        unsigned flags=m->flags, pos=0;
        int ids[rows]={0}, batches[]={1,7,23,24,25,25,26,rows,1};
        char error[WM_ERROR_SIZE]={0};
        for (unsigned j=0;j<sizeof(batches)/sizeof(*batches);j++) {
            for (unsigned pass=0;pass<2;pass++) {
                m->flags=pass ? flags : flags & ~WM_ATTN;
                op.out=pass ? out : ref;
                if (wm_run(m,&op,1,ids,batches[j],pos,NULL,0,error)) {
                    fprintf(stderr,"convolution failed %s\n",error);
                    exit(1);
                }
            }
            if (memcmp(ref.contents,out.contents,out.length)) {
                fprintf(stderr,"convolution differs at position %u batch %d\n",pos,batches[j]);
                exit(1);
            }
            pos+=batches[j];
        }
        [x release]; [taps release]; [out release]; [ref release];
    }
}

// Check both destinations. The next mixer consumes the normalized
// output while later layers still read the updated residual.
static void inject_norm(WMMetal *m, unsigned batch) {
    @autoreleasepool {
        enum { width=2048, pitch=width*4 };
        unsigned count=pitch*batch;
        id<MTLBuffer> input=buffer(m,batch*width,true), gates=buffer(m,batch*4,true);
        id<MTLBuffer> gain=buffer(m,pitch,true), residual=buffer(m,count,true), copy=buffer(m,count,false);
        id<MTLBuffer> out=buffer(m,count,false), ref=buffer(m,count,false);
        memcpy(copy.contents,residual.contents,residual.length);
        wm_op ops[]={
            {.kind=RESIDUAL_STREAMS_INJECT,.groups=4,.out=copy,.x=input,.y=gates,.weight=gain,
             .params={.width=width,.stride=4,.outStep=pitch,.xStep=width,.yStep=4}},
            {.kind=NORMALIZATION_RMS,.groups=4,.out=ref,.x=copy,.y=gain,.weight=gain,
             .params={.width=width,.outStep=pitch,.xStep=pitch,.eps=1e-5f}}
        };
        char error[WM_ERROR_SIZE]={0};
        int ids[batch];
        memset(ids,0,sizeof ids);
        for (int i=0;i<2;i++) {
            if (wm_run(m,ops+i,1,ids,batch,11,NULL,0,error)) {
                fprintf(stderr,"separate injection and normalization failed %s\n",error);
                exit(1);
            }
        }
        ops[0].out=ops[1].x=residual;
        ops[1].out=out;
        if (!wm_inject_norm(ops,2) || wm_run(m,ops,2,ids,batch,11,NULL,0,error) ||
            memcmp(out.contents,ref.contents,out.length) || memcmp(copy.contents,residual.contents,copy.length)) {
            fprintf(stderr,"fused injection and normalization differ %s\n",error);
            exit(1);
        }
        [input release]; [gates release]; [gain release]; [residual release];
        [copy release]; [out release]; [ref release];
    }
}

// Compare paired columns with the single-column SIMD kernel, including
// the last state for a subsequent call at a nonzero prompt position.
static void delta_pair(WMMetal *m, bool mistral) {
    @autoreleasepool {
        enum { batch=35, width=128, groups=512, state=batch*groups, count=state+width*groups };
        unsigned heads=mistral ? groups/64 : groups/width;
        unsigned stride=mistral ? 64 : 256;
        unsigned xp=mistral ? heads*width*4+groups*3 : 2*stride+groups;
        unsigned gates=mistral ? 3*heads : heads;
        id<MTLBuffer> x=buffer(m,batch*xp,true), decay=buffer(m,batch*heads,true), beta=buffer(m,batch*gates,true);
        id<MTLBuffer> out=buffer(m,count,true), ref=buffer(m,count,false);
        for (unsigned i=0;i<batch*xp;i++) ((float *)x.contents)[i]*=0.0625f;
        wm_op op={.kind=mistral ? RECURRENT_GDP : RECURRENT_DELTA,.groups=groups,.out=ref,.x=x,.y=decay,.weight=beta,
                  .params={.width=width,.headsPerKV=mistral ? 3 : 2,.stride=stride,.state=state,
                           .xStep=xp,.yStep=heads,.wStep=gates,.outStep=groups}};
        int ids[batch]={0};
        char error[WM_ERROR_SIZE]={0};
        for (unsigned pos=0;pos<=batch;pos+=batch) {
            memcpy(ref.contents,out.contents,out.length);
            op.out=ref;
            wm_params p=wm_batch(&op,pos,batch);
            WMGrid g=wm_grid(&op,p);
            if (!mistral) g.kernel=RECURRENT_DELTA_128;
            id<MTLCommandBuffer> cb=[m->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            wm_encode(m,enc,g,p);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            op.out=out;
            if (cb.status!=MTLCommandBufferStatusCompleted || wm_run(m,&op,1,ids,batch,pos,NULL,0,error) ||
                memcmp(ref.contents,out.contents,out.length)) {
                fprintf(stderr,"%s paired columns differ at %u %s\n",mistral ? "Mistral" : "Qwen",pos,error);
                exit(1);
            }
        }
        [x release]; [decay release]; [beta release]; [out release]; [ref release];
    }
}

int main(void) {
    @autoreleasepool {
        NSData *data = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        NSString *source = [[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] autorelease];
        if (!source.length) {
            fprintf(stderr, "pipe the output of go run ./testdata/metal.go to this test\n");
            return 1;
        }
        char error[WM_ERROR_SIZE] = {0};
        WMMetal *m = wm_open(source.UTF8String, error);
        if (!m) {
            fprintf(stderr, "%s\n", error);
            return 1;
        }
        for (int individual=0;individual<=1;individual++) {
            compare_index(m,2045,19,individual);
            compare_index(m,16373,32,individual);
            compare_index(m,16373,64,individual);
            compare_index(m,130997,64,individual);
            compare_index(m,131071,1,individual);
        }
        for (unsigned bits=0;bits<=8;bits+=4) {
            selected_attention(m,2044,13,bits);
            selected_attention(m,8101,32,bits);
            selected_attention(m,131071,1,bits);
            if (bits) {
                compare(m, 0, 8, bits);
                compare(m, 1234, 33, bits);
                compare(m, 2040, 23, bits);
                compare(m, 4095, 17, bits);
            }
            compare(m, 128, 1, bits);
            compare(m, 2047, 2, bits);
            compare(m, 2048, 1, bits);
            compare(m, 2048, 2, bits);
            compare(m, 4096, 35, bits);
            compare(m, 8191, 17, bits);
            compare(m, 16384, 3, bits);
        }
        // Exercise the final cache slot of large windows with populated
        // keys and values, without a full language model prefill.
        compare(m, 131071, 1, 8);
        compare(m, 262143, 1, 4);
        sliced_attention(m,0,16);
        sliced_attention(m,0,39);
        sliced_attention(m,113,32);
        sliced_attention(m,113,67);
        const unsigned formats[]={WM_FRACTIONAL,WM_NVFP4}, batches[]={48,64,65,117,127,128};
        for (unsigned i=0;i<sizeof(formats)/sizeof(*formats);i++) {
            muse_mlp(m,formats[i],117);
            muse_mlp(m,formats[i],128);
            narrow_projection(m,formats[i]);
            for (unsigned j=0;j<sizeof(batches)/sizeof(*batches);j++)
                projection(m,formats[i],batches[j],false);
            projection(m,formats[i],67,true);
        }
        normalization(m,2048,4);
        normalization(m,3072,1);
        normalization(m,6656,1);
        convolution(m);
        project_streams(m);
        inject_norm(m,1);
        inject_norm(m,7);
        inject_norm(m,17);
        delta_pair(m,false);
        delta_pair(m,true);
        // Aborted model opens release buffers before closing the device
        // and unmapping the cache, without submitting a first command.
        size_t bytes=16*getpagesize();
        void *pages=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
        if (pages==MAP_FAILED) return 1;
        for (int i=0;i<16;i++) {
            void *ptr=wm_mapped(m,(char *)pages+i*getpagesize(),getpagesize());
            if (!ptr) return 1;
            wm_release(ptr);
        }
        wm_close(m);
        munmap(pages,bytes);
        puts("Metal attention, projections and normalization pass");
    }
    return 0;
}
