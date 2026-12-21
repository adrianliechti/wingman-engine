// Exercise the full Qwen4 attention layout without a checkpoint. Running
// selection separately leaves the ordered list unavailable and gives a
// dense reference on the same GPU, including the ordinary softmax order.
#import "../gpu_metal_darwin.m"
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
            {.kind=individual ? M_INDEX : Q_INDEX_SCORE, .groups=1, .out=scores, .x=queries, .y=keys, .weight=weights,
             .params={.width=128, .stride=budget, .headsPerKV=4, .xStep=512, .wStep=4, .outStep=groups}},
            {.kind=individual ? M_SELECT : Q_SELECT_BLOCKS, .groups=1, .out=mask, .x=scores, .y=keys, .weight=queries,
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
            {.kind=Q_SELECT_BLOCKS, .groups=1, .out=mask, .x=ranks, .y=q, .weight=q,
             .params={.width=groups, .stride=512, .outStep=groups+1, .xStep=groups}},
            {.kind=SCORE, .groups=heads, .out=scores, .x=q, .y=k, .weight=mask,
             .params={.width=width, .stride=kv, .headsPerKV=8, .indexed=WM_BLOCK_MASK,
                      .xStep=hidden, .outStep=pitch, .wStep=groups+1}},
            {.kind=SOFTMAX, .groups=heads, .out=scores, .x=scores, .y=q, .weight=q,
             .params={.width=width, .xStep=pitch, .outStep=pitch}},
            {.kind=MIX, .groups=hidden, .out=out, .x=scores, .y=v, .weight=q,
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
        if ((flags & WM_ATTN) && m->pipeline[SCORE_BLOCKS] && !compactPitch) exit(1);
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
            {.kind=SCORE, .groups=heads, .out=scores, .x=q, .y=k, .weight=list,
             .params={.width=width, .stride=width, .headsPerKV=heads, .indexed=WM_SELECTED_KEYS,
                      .kvBits=bits, .window=window, .xStep=hidden, .outStep=pitch, .wStep=window}},
            {.kind=SOFTMAX, .groups=heads, .out=scores, .x=scores, .y=q, .weight=q,
             .params={.width=width, .window=window, .xStep=pitch, .outStep=pitch}},
            {.kind=MIX, .groups=hidden, .out=out, .x=scores, .y=v, .weight=list,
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
        if (!(m->flags & WM_ATTN) || !m->pipeline[SCORE_MM]) return;
        const unsigned n=67, pos=523, heads=16, width=128, hidden=heads*width;
        unsigned pitch=(pos+n)*heads, slots=window ? window+n : 0;
        unsigned cacheRows=slots ? slots : pos+n;
        id<MTLBuffer> input=buffer(m,hidden*n,true), output=buffer(m,hidden*n,false);
        id<MTLBuffer> keys=buffer(m,cacheRows*width,true), values=buffer(m,cacheRows*width,true);
        id<MTLBuffer> full=buffer(m,n*pitch,false);
        id<MTLBuffer> small=buffer(m,rows*(window ? heads*window : pitch),false);
        wm_op ops[]={
            {.kind=SCORE, .groups=heads, .out=full, .x=input, .y=keys, .weight=input,
             .params={.width=width,.xStep=hidden,.outStep=pitch,.stride=width,.headsPerKV=heads,
                      .window=window,.slots=slots}},
            {.kind=SOFTMAX, .groups=heads, .out=full, .x=full, .y=input, .weight=input,
             .params={.width=width,.xStep=pitch,.outStep=pitch,.window=window}},
            {.kind=MIX, .groups=hidden, .out=output, .x=full, .y=values, .weight=input,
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
        if (wm_run(m,ops,3,ids,n,pos,ref,bytes,error)) {
            fprintf(stderr,"dense attention reference failed: %s\n",error);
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
        // Verify all siblings at once, then compact a non-contiguous
        // path and compare every retained row with a fresh linear run.
        const unsigned char parent[]={0,0,0,2,2,1,4,6,5,8,7,10,9,11,13,14};
        const unsigned char path[]={0,2,4,6,7,10,11,13,14,15};
        id<MTLBuffer> rotated=buffer(m,hidden*sizeof(parent),false);
        wm_op branch[]={
            {.kind=Q_ROPE4, .groups=heads, .out=rotated, .x=input, .y=input, .weight=input,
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
                {.kind=PROJECT, .out=values, .params={.stride=width,.slots=slots}},
                {.kind=Q_ROPE4, .out=keys, .params={.stride=width,.slots=slots}}
            };
            if (bits) {
                // Pack the physical rows in their existing order.
                int *zero=calloc(cacheRows,sizeof(int));
                for (int i=0;i<2;i++) {
                    wm_op *pack=&writes[i];
                    pack->kind=PACK_KV;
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

// Check complete and partial 64-row tiles against the FP32 projection,
// including a value-cache write that wraps across the end of the ring.
static void projection(WMMetal *m, unsigned format, unsigned n, bool ring) {
    @autoreleasepool {
        const unsigned width=256, rows=n==128 ? 4096 : 512, elements=width*rows, words=elements/8;
        unsigned slots=ring ? n+7 : n, count=slots*rows;
        id<MTLBuffer> x=buffer(m,n*width,true), w=buffer(m,words+elements/64+1,false);
        id<MTLBuffer> out=buffer(m,count,false), ref=buffer(m,count,false);
        unsigned *data=w.contents;
        for (unsigned i=0;i<words;i++) data[i]=next_word();
        if (format==WM_FRACTIONAL) {
            // FP16 scale and signed offset for every 256 weights.
            for (unsigned i=0;i<elements/256;i++) data[words+i]=0xc7801800u+(next_word()&255);
        } else {
            for (unsigned i=0;i<elements/64;i++) data[words+i]=0x39393939u+(next_word()&0x03030303u);
            ((float *)w.contents)[words+elements/64]=0.005f;
        }
        wm_op op={.kind=PROJECT, .groups=rows, .out=ref, .x=x, .y=x, .weight=w,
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
        if (!ring && format==WM_FRACTIONAL) {
            // A linear stride forces the generic scatter kernel to
            // process exactly the same inputs with the old K tile.
            id<MTLBuffer> scatter=buffer(m,count,false);
            op.out=scatter;
            op.params.stride=rows;
            op.params.outStep=0;
            if (wm_run(m,&op,1,tokens,n,0,NULL,0,error) ||
                memcmp(scatter.contents,out.contents,count*sizeof(float))) {
                fprintf(stderr,"fractional projection differs for %u rows: %s\n",n,error);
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
        id<MTLComputePipelineState> wide=m->pipeline[RMS_WIDE];
        int tokens[batch]={0};
        char error[WM_ERROR_SIZE]={0};
        wm_op op={.kind=Q_RMS, .groups=groups, .y=gain, .weight=gain,
                  .params={.width=width, .xStep=pitch, .outStep=pitch, .eps=1e-6f}};
        for (unsigned mode=0;mode<=2;mode++) {
            op.params.headsPerKV=mode;
            // Exercise the in-place update used around Muse residuals.
            for (unsigned pass=0;pass<2;pass++) {
                m->pipeline[RMS_WIDE]=pass ? wide : nil;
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

int main(void) {
    @autoreleasepool {
        NSMutableString *source = [NSMutableString string];
        for (NSString *name in @[@"params.h", @"kernels.metal", @"qwen4.metal", @"mistral.metal",
                                  @"inkling.metal", @"dflash.metal", @"selector.metal", @"prefill.metal", @"experts.metal", @"decode.metal"]) {
            NSString *path = [@"native" stringByAppendingPathComponent:name];
            NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
            if (!text) {
                fprintf(stderr, "cannot read %s\n", path.UTF8String);
                return 1;
            }
            [source appendString:text];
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
        projection(m,WM_FRACTIONAL,64,false);
        projection(m,WM_FRACTIONAL,117,false);
        projection(m,WM_FRACTIONAL,128,false);
        projection(m,WM_FRACTIONAL,67,true);
        projection(m,WM_NVFP4,64,false);
        projection(m,WM_NVFP4,67,true);
        normalization(m,2048,4);
        normalization(m,3072,1);
        normalization(m,6656,1);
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
