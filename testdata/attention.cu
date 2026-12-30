// Exercise the full Qwen4 attention dimensions without a model download.
// Compare compact attention to the dense, masked path including partial
// groups of four, nonzero context offsets and in-place softmax.
#include <cuda_runtime.h>
#include "../internal/gpu/gpu.h"
#include "../internal/kernels/portable.h"
#include "../internal/kernels/attention/tree.cuh"
#include "../internal/kernels/attention/prefill.cuh"
#include "../internal/kernels/attention/compact.cuh"
#include "../internal/kernels/attention/decode.cuh"
#include "../internal/kernels/attention/window.cuh"
#include "../internal/kernels/attention/softmax.cuh"
#include "../internal/kernels/attention/flash.cuh"
#include "../internal/kernels/attention/muse_flash.cuh"
#include "../internal/kernels/attention/selector.cuh"
#include "../internal/kernels/projection/prefill.cuh"
#include "../internal/kernels/projection/tensor.cuh"
#include "../internal/kernels/attention/index.cuh"
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <cstdlib>

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}

static float *alloc(unsigned n, bool random=false) {
    float *v;
    check(cudaMallocManaged(&v,n*sizeof(float)));
    if (random) for (unsigned i=0;i<n;i++) v[i]=float(rand()%4095-2047)/2048;
    return v;
}

// Check online attention against ordinary FP32 kernels, including a
// wrapped KV ring and transitions to the sparse selectors. The kernel
// rounds operands to FP16, while the dot products accumulate in FP32.
template<uint D,uint Index,bool Relative=false>
static void checkFlash(const float *want,const float *q,const float *k,const float *v,
                       const float *list,wm_params p,wm_relative rel={}) {
    if (CUDART_VERSION<12000) return;
    cudaFuncAttributes attr={};
    check(cudaFuncGetAttributes(&attr,wm_attention_flash<D,Index,Relative>));
    if (attr.binaryVersion<80 || attr.ptxVersion<80) return;
    uint first=!Index && p.window && p.position+1>p.window ? p.position+1-p.window : 0;
    uint count=p.position+p.batch-first, heads=p.groups/p.headsPerKV, hidden=p.groups*D;
    auto data=alloc(count*heads*D), got=alloc(p.batch*hidden);
    wm_attention_flash_pack<D><<<dim3((count*(D/4)+255)/256,heads),256>>>((uint2 *)data,k,v,p,first,count);
    dim3 grid=Relative ? dim3((p.batch+31)/32,p.groups) : dim3((p.batch+3)/4,p.groups/8);
    wm_attention_flash<D,Index,Relative><<<grid,dim3(32,4)>>>(
        got,q,(const uint2 *)data,list,p,first,count,hidden,rel);
    check(cudaDeviceSynchronize());
    double sq=0,norm=0;
    for (uint i=0;i<p.batch*hidden;i++) {
        double err=got[i]-want[i];
        if (!(fabs(err)<0.002)) {
            std::fprintf(stderr,"FP16 attention index mode %u position=%u index=%u got=%g expected=%g\n",
                         Index,p.position,i,got[i],want[i]);
            std::exit(1);
        }
        sq+=err*err;
        norm+=want[i]*want[i];
    }
    if (!(sq<1e-6*norm)) {
        std::fprintf(stderr,"FP16 attention position=%u relative error=%g\n",p.position,sqrt(sq/norm));
        std::exit(1);
    }
    if (D==128 && !Index && !Relative && p.headsPerKV==16) {
        auto grouped=alloc(p.batch*hidden);
        wm_launch_attention_muse_prefill(nullptr,grouped,q,k,v,(uint2 *)data,p,first,count,hidden);
        check(cudaDeviceSynchronize());
        for (uint i=0;i<p.batch*hidden;i++) {
            if (grouped[i]!=got[i]) {
                std::fprintf(stderr,"Muse attention position=%u index=%u got=%g want=%g\n",
                             p.position,i,grouped[i],got[i]);
                std::exit(1);
            }
        }
        check(cudaFree(grouped));
    }
    check(cudaFree(got));
    check(cudaFree(data));
}

// Three query heads share a KV head. Exercise a partial final warp,
// the learned sink, the relative cutoff, and both sides of a ring wrap.
static void inklingAttention() {
    constexpr uint heads=6, width=128, hidden=heads*width, kv=2*width, extent=1024;
    struct Case { uint pos, batch, window; };
    for (Case c : {Case{0,37,0},Case{1001,76,0},Case{0,129,1024},
                   Case{992,117,1024},Case{3057,95,1024},Case{4610,39,0},
                   Case{WM_FUSED_LIMIT-35,35,0},Case{WM_FUSED_LIMIT-35,35,1024}}) {
        uint n=c.batch, end=c.pos+n, slots=c.window ? c.window+2048 : end;
        uint pitch=heads*std::min(end,slots);
        wm_params p={};
        p.width=width; p.groups=heads; p.headsPerKV=3;
        p.position=p.origin=c.pos; p.batch=n;
        p.window=c.window; p.slots=slots;
        p.xStep=hidden; p.outStep=pitch; p.stride=kv;
        auto q=alloc(n*hidden,true), k=alloc(slots*kv,true), v=alloc(slots*kv,true);
        auto rel=alloc(n*heads*16,true), proj=alloc(extent*16,true), sink=alloc(n*heads,true);
        auto scores=alloc(n*pitch), want=alloc(n*hidden);
        sink[heads+1]=30.f;
        wm_params norm=p,mix=p;
        norm.xStep=heads*16; norm.yStep=heads; norm.width=16; norm.stride=extent;
        mix.groups=mix.outStep=hidden; mix.xStep=pitch;
        wm_attention_score_prefill<<<dim3((end+63)/64,heads,(n+31)/32),128>>>(scores,q,k,nullptr,p);
        wm_attention_inkling_softmax<<<dim3(heads,n),32>>>(scores,rel,sink,(const uint *)proj,norm,nullptr);
        wm_attention_mix_prefill<<<dim3(heads,(n+7)/8),32>>>(want,scores,v,mix);
        checkFlash<128,0,true>(want,q,k,v,nullptr,p,{rel,sink,proj,extent});
        for (auto ptr : {q,k,v,rel,proj,sink,scores,want}) check(cudaFree(ptr));
    }
}

// The DFlash assistant sees every mask in the block. Compare each
// stage against the original 32-lane dot product and value reduction.
// Include the target's single-token reduction on both sides of 32K.
static void museDecode() {
    struct Case { uint pos, batch, window; };
    for (Case c : {Case{65,1,0},Case{2851,1,2048},Case{32781,1,0},
                   Case{16,3,2048},Case{2045,8,2048},Case{4121,16,2048}}) {
        const bool draft=c.batch>1;
        uint heads=draft ? 8 : 32, hidden=heads*128, n=c.batch;
        uint slots=c.window ? c.window+16 : c.pos+n;
        uint pitch=heads*std::min(c.pos+n,c.window ? c.window : slots);
        wm_params p={};
        p.width=128; p.groups=heads; p.headsPerKV=draft ? 4 : 16;
        p.stride=256; p.xStep=hidden; p.outStep=pitch;
        p.origin=p.position=c.pos; p.batch=n; p.bidirectional=draft;
        p.window=c.window; p.slots=c.window ? slots : 0;
        auto q=alloc(n*hidden,true), k=alloc(slots*256,true), v=alloc(slots*256,true);
        auto scores=alloc(n*pitch), ref=alloc(n*pitch);
        auto out=alloc(n*hidden), want=alloc(n*hidden);
        wm_attention_score<<<dim3(pitch,n),32>>>(ref,q,k,nullptr,p,nullptr);
        wm_launch_gqa_score<false>(nullptr,scores,q,k,p,nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref,scores,n*pitch*sizeof(float))) {
            std::fprintf(stderr,"Muse score pos=%u batch=%u differs\n",c.pos,n);
            std::exit(1);
        }
        p.xStep=pitch; p.groups=p.outStep=hidden;
        if (draft) {
            wm_attention_mix<<<dim3(hidden,n),32>>>(want,ref,v,nullptr,p,nullptr);
            wm_attention_mix_dflash<<<dim3(heads/4,4,n),dim3(32,32)>>>(out,scores,v,p);
        } else {
            wm_attention_mix_decode<<<heads*4,dim3(32,8)>>>(want,ref,v,p);
            wm_attention_mix_decode_gqa<false,1><<<dim3(heads,2),dim3(32,8)>>>(out,scores,v,p);
        }
        check(cudaDeviceSynchronize());
        if (std::memcmp(out,want,n*hidden*sizeof(float))) {
            std::fprintf(stderr,"Muse mix pos=%u batch=%u differs\n",c.pos,n);
            std::exit(1);
        }
        for (auto a : {q,k,v,scores,ref,out,want}) check(cudaFree(a));
    }
    std::printf("Muse single-token and DFlash masked attention pass\n");
}

// Build each root-to-node history independently and run ordinary
// one-token attention on it. Include siblings, a window transition,
// and a retained branch whose physical rows cross the end of a ring.
static void museTree() {
    constexpr uint n=16, heads=16, width=128, hidden=heads*width;
    unsigned char parent[n]={0,0,0,1,2,2,4,6,1,6,9,10,8,11,13,14};
    wm_tree *tree;
    check(cudaMallocManaged(&tree,sizeof(wm_tree)));
    if (!wm_build_tree(tree,parent,n)) std::exit(1);
    struct Case { uint pos, window; };
    for (Case c : {Case{529,0},Case{110,113},Case{383,113},Case{2051,0},Case{25389,0},Case{32793,0}}) {
        const uint slots=c.window ? c.window+n : c.pos+n;
        const uint keys=c.window ? c.window : slots, pitch=keys*heads;
        wm_params p={};
        p.width=p.stride=width; p.groups=p.headsPerKV=heads;
        p.origin=p.position=c.pos; p.batch=n;
        p.window=c.window; p.slots=c.window ? slots : 0;
        p.xStep=hidden; p.outStep=pitch;
        auto q=alloc(n*hidden,true), rot=alloc(n*hidden), k=alloc(slots*width,true), v=alloc(slots*width,true);
        auto scores=alloc(n*pitch), out=alloc(n*hidden), ref=alloc(hidden);
        auto k1=alloc(slots*width), v1=alloc(slots*width), q1=alloc(hidden);
        wm_params rope=p,norm=p,mix=p;
        rope.stride=0; rope.headsPerKV=5; rope.outStep=hidden; rope.theta=10000; rope.eps=1e-5;
        norm.xStep=mix.xStep=pitch;
        mix.groups=mix.outStep=hidden;
        wm_attention_tree_rope<<<dim3(heads,n),32>>>(rot,q,nullptr,rope,tree);
        wm_launch_gqa_score<true>(nullptr,scores,rot,k,p,tree);
        if (keys>2048)
            wm_attention_softmax_long<<<dim3(heads,n),keys>8192 ? 1024 : 512>>>(scores,scores,norm,tree);
        else
            wm_attention_tree_softmax<<<dim3(heads,n),32>>>(scores,scores,norm,tree);
        wm_attention_mix_decode_gqa<true><<<dim3(heads/2,2,n),dim3(32,8)>>>(out,scores,v,mix,tree);
        if (keys<=2048) {
            auto fused=alloc(n*hidden);
            wm_attention_window<true><<<dim3(heads/4,n),dim3(32,8)>>>(fused,rot,k,v,p,hidden,tree);
            check(cudaDeviceSynchronize());
            if (!std::equal(out,out+n*hidden,fused)) {
                std::fprintf(stderr,"fused Muse tree attention differs at position %u\n",c.pos);
                std::exit(1);
            }
            check(cudaFree(fused));
        }
        check(cudaDeviceSynchronize());
        std::copy_n(k,slots*width,k1);
        std::copy_n(v,slots*width,v1);
        for (uint t=0;t<n;t++) {
            uint depth=tree->depth[t];
            for (uint j=0;j<=depth;j++) {
                uint dst=((c.pos+j)%slots)*width, src=((c.pos+tree->path[t][j])%slots)*width;
                std::copy_n(k+src,width,k1+dst);
                std::copy_n(v+src,width,v1+dst);
            }
            p.batch=rope.batch=norm.batch=mix.batch=1;
            p.position=rope.position=norm.position=mix.position=c.pos+depth;
            wm_attention_rope<<<heads,32>>>(q1,q+t*hidden,nullptr,nullptr,rope,nullptr);
            wm_attention_score<<<keys*heads,32>>>(scores,q1,k1,nullptr,p,nullptr);
            wm_attention_softmax<<<heads,32>>>(scores,scores,nullptr,nullptr,norm,nullptr);
            wm_attention_mix_decode<<<hidden/32,dim3(32,8)>>>(ref,scores,v1,mix);
            check(cudaDeviceSynchronize());
            if (!std::equal(q1,q1+hidden,rot+t*hidden) || !std::equal(ref,ref+hidden,out+t*hidden)) {
                std::fprintf(stderr,"Muse tree attention differs at position %u, node %u\n",c.pos,t);
                std::exit(1);
            }
        }
        p.position=c.pos;
        wm_kept_rows kept={};
        kept.count=tree->depth[n-1]+1;
        std::copy_n(tree->path[n-1],kept.count,kept.row);
        wm_attention_tree_keep<<<1,256>>>((uint *)k,p,kept);
        check(cudaDeviceSynchronize());
        for (int i=0;i<kept.count;i++) {
            uint off=((c.pos+i)%slots)*width;
            if (!std::equal(k+off,k+off+width,k1+off)) std::exit(1);
        }
        for (auto ptr : {q,rot,k,v,scores,out,ref,k1,v1,q1}) check(cudaFree(ptr));
    }
    check(cudaFree(tree));
    std::printf("Muse tree rotation, attention and compaction pass\n");
}

static void museAttention() {
    constexpr uint heads=32, width=128, hidden=heads*width, kv=2*width;
    struct Window { uint pos, batch, window; };
    for (Window c : {Window{0,35,0},Window{512,512,0},Window{913,128,0},Window{64,123,2048},Window{1536,83,2048},
                     Window{2021,97,2048},Window{4871,129,2048},Window{6127,512,2048}}) {
        uint n=c.batch, limit=c.pos+n, slots=c.window ? c.window+512 : limit;
        uint pitch=heads*std::min(limit,c.window ? c.window : limit);
        wm_params p={};
        p.width=width; p.groups=heads; p.headsPerKV=16;
        p.position=p.origin=c.pos; p.batch=n;
        p.window=c.window; p.slots=c.window ? slots : 0;
        p.xStep=hidden; p.outStep=pitch; p.stride=kv;
        auto q=alloc(n*hidden,true), k=alloc(slots*kv,true), v=alloc(slots*kv,true);
        auto scores=alloc(n*pitch), wide=alloc(n*hidden);
        // Put a large key in the last tile, past the initial softmax peak.
        for (uint j=0;j<width;j++) {
            q[(n-1)*hidden+j]=2;
            k[((limit-1)%slots)*kv+j]=8;
        }
        wm_params norm=p,mix=p;
        norm.xStep=mix.xStep=pitch;
        mix.groups=mix.outStep=hidden;
        wm_attention_score_prefill<<<dim3((limit+63)/64,heads,(n+31)/32),128>>>(scores,q,k,nullptr,p);
        wm_attention_softmax_block<8><<<dim3(heads,n),256>>>(scores,scores,norm);
        wm_attention_mix_prefill<<<dim3(heads,(n+7)/8),32>>>(wide,scores,v,mix);
        checkFlash<128,0>(wide,q,k,v,nullptr,p);
        if (c.window) {
            // The FP32 path must preserve the calibrated model's
            // results, including short softmax rows and wrapped keys.
            uint keys=std::min(limit,c.window);
            wm_attention_score_gqa<<<dim3((keys+511)/512,heads/4,n),dim3(32,4)>>>(scores,q,k,p);
            if (keys>768) wm_attention_softmax_block<8><<<dim3(heads,n),256>>>(scores,scores,norm);
            else wm_attention_softmax<<<dim3(heads,n),32>>>(scores,scores,nullptr,nullptr,norm,nullptr);
            wm_attention_mix_decode_gqa<<<dim3(heads/2,2,n),dim3(32,8)>>>(wide,scores,v,mix);
            auto fused=alloc(n*hidden);
            wm_attention_window<<<dim3(heads/4,n),dim3(32,8)>>>(fused,q,k,v,p,hidden);
            check(cudaDeviceSynchronize());
            for (uint i=0;i<n*hidden;i++) {
                if (fused[i]!=wide[i]) {
                    std::fprintf(stderr,"window position=%u index=%u got=%g want=%g\n",c.pos,i,fused[i],wide[i]);
                    std::exit(1);
                }
            }
            check(cudaFree(fused));
        }
        for (auto ptr : {q,k,v,scores,wide}) check(cudaFree(ptr));
    }
}

// A single high-scoring key near the end of a 256K prompt checks the
// absolute packing offsets and the causal mask without dense score storage.
static void museLongPrompt() {
    constexpr uint end=262144, n=32, heads=16, d=128, width=heads*d;
    wm_params p={};
    p.width=p.stride=d;
    p.groups=p.headsPerKV=heads;
    p.xStep=width;
    p.batch=n;
    p.position=p.origin=end-n;
    auto k=alloc(end*d),v=alloc(end*d),q=alloc(n*width),want=alloc(n*width);
    std::fill_n(k,end*d,0.f);
    std::fill_n(v,end*d,0.f);
    std::fill_n(q,n*width,2.f);
    for (uint i=0;i<d;i++) {
        k[(end-7)*d+i]=8.f;
        v[(end-7)*d+i]=float(i+1)/128.f;
    }
    for (uint i=0;i<n*width;i++)
        want[i]=i/width<n-7 ? 0.f : v[(end-7)*d+i%d];
    checkFlash<128,0>(want,q,k,v,nullptr,p);
    for (auto ptr : {k,v,q,want}) check(cudaFree(ptr));
}

// The ordinary decode path and tree verification must use the same
// in-place normalization, including partial warps and the longest row.
static void longSoftmax() {
    for (uint count : {2049u,8192u,8193u,131071u,262144u}) {
        constexpr uint heads=4;
        wm_params p={};
        p.width=128; p.groups=heads; p.position=count-1; p.batch=1;
        p.xStep=p.outStep=count*heads;
        auto scores=alloc(p.xStep,true), ref=alloc(p.outStep);
        scores[count-1]=14.f;
        wm_attention_softmax<<<heads,32>>>(ref,scores,nullptr,nullptr,p,nullptr);
        wm_attention_softmax_long<<<heads,count>8192 ? 1024 : 512>>>(scores,scores,p,nullptr);
        check(cudaDeviceSynchronize());
        for (uint i=0;i<p.outStep;i++) if (ref[i]!=scores[i]) {
            std::fprintf(stderr,"softmax count=%u index=%u got=%g want=%g\n",count,i,scores[i],ref[i]);
            std::exit(1);
        }
        check(cudaFree(scores));
        check(cudaFree(ref));
    }
    std::printf("Muse long softmax passes\n");
}

// Muse's calibrated MLP is sensitive to rounding in attention. Check
// subgroup tails, window boundaries and a wrapped ring for each KV type.
static void groupedScores() {
    constexpr uint batch=17, heads=8, width=128, window=2048, slots=window+512;
    auto q=alloc(batch*heads*width,true), k=alloc(slots*width,true);
    auto ref=alloc(batch*heads*window), scores=alloc(batch*heads*window);
    wm_params p={};
    p.groups=heads; p.headsPerKV=heads; p.window=window; p.slots=slots;
    p.batch=batch; p.width=p.stride=width; p.xStep=heads*width; p.outStep=heads*window;
    for (uint bits : {0u,8u,4u}) for (uint pos : {0u,503u,2037u,4091u}) {
        p.position=pos; p.kvBits=bits;
        uint keys=pos+batch<window ? pos+batch : window;
        wm_attention_score<<<dim3(keys*heads,batch),32>>>(ref,q,k,nullptr,p,nullptr);
        wm_attention_score_gqa<<<dim3((keys+511)/512,heads/4,batch),dim3(32,4)>>>(scores,q,k,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<batch;t++) {
            uint count=pos+t+1<window ? pos+t+1 : window;
            for (uint i=t*p.outStep;i<t*p.outStep+count*heads;i++) {
                if (ref[i]!=scores[i]) {
                    std::fprintf(stderr,"GQA KV%u pos=%u index=%u got=%g want=%g\n",
                                 bits,pos,i,scores[i],ref[i]);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("Muse grouped scores pass\n");
    for (auto b : {q,k,ref,scores}) check(cudaFree(b));
}

// Individual-key selection can cross the dense boundary in one launch.
// Include signed scores, ties and keys far earlier than the visible width.
static void selectedKeys() {
    constexpr uint batch=19, heads=16, width=256, top=2048, limit=WM_FUSED_LIMIT;
    auto q=alloc(batch*heads*width,true), k=alloc(limit*width,true), v=alloc(limit*width,true);
    auto ranks=alloc(batch*limit), list=alloc(batch*top);
    auto expected=alloc(batch*top), baseline=alloc(batch*limit);
    auto iq=alloc(batch*512,true), ik=alloc(limit*128,true), iw=alloc(batch*4,true);
    auto ref=alloc(batch*std::max(limit,heads*top)), scores=alloc(batch*heads*top);
    auto want=alloc(batch*heads*width), mixed=alloc(batch*heads*width);
    for (uint pos : {2041u,8200u-batch,limit-batch}) {
        for (uint t=0;t<batch;t++)
            for (uint j=0;j<limit;j++)
                ranks[t*limit+j]=t%3==0 ? 0.f : float(int(rand()%31)-(t%3==1 ? 36 : 14));
        wm_params p={};
        p.position=pos; p.batch=batch; p.stride=top;
        p.xStep=512; p.wStep=p.headsPerKV=4; p.width=128; p.outStep=limit;
        wm_attention_mistral_index<<<dim3(pos+batch,batch),32>>>(baseline,iq,ik,reinterpret_cast<const uint *>(iw),p,nullptr);
        wm_attention_index_warp<false><<<dim3((pos+batch+7)/8,(batch+3)/4),dim3(32,8)>>>(ref,iq,ik,iw,p);
        p.xStep=limit; p.outStep=top;
        wm_attention_mistral_select<<<dim3(1,batch),32>>>(expected,ranks,nullptr,nullptr,p,nullptr);
        wm_attention_select_radix<false><<<batch,256>>>(list,ranks,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<batch;t++) {
            uint n=pos+t+1;
            if (n<=top) continue;
            for (uint j=0;j<n;j++) {
                if (baseline[t*limit+j]!=ref[t*limit+j]) {
                    std::fprintf(stderr,"index pos=%u key=%u got=%g want=%g\n",pos+t,j,ref[t*limit+j],baseline[t*limit+j]);
                    std::exit(1);
                }
            }
            std::vector<uint> indices(n);
            for (uint i=0;i<n;i++) indices[i]=i;
            std::stable_sort(indices.begin(),indices.end(),[&](uint a,uint b) {
                return ranks[t*limit+a]>ranks[t*limit+b];
            });
            std::sort(indices.begin(),indices.begin()+top);
            for (uint i=0;i<top;i++) {
                if (list[t*top+i]!=indices[i] || expected[t*top+i]!=indices[i]) {
                    std::fprintf(stderr,"selection pos=%u rank=%u got=%g want=%u\n",pos+t,i,list[t*top+i],indices[i]);
                    std::exit(1);
                }
            }
        }
        p.window=top; p.groups=p.headsPerKV=heads; p.width=p.stride=width;
        p.indexed=WM_SELECTED_KEYS; p.xStep=heads*width; p.outStep=heads*top; p.wStep=top;
        wm_params params=p;
        auto indices=reinterpret_cast<const uint *>(list);
        wm_attention_score<<<dim3(heads*top,batch),32>>>(ref,q,k,indices,p,nullptr);
        wm_attention_score_selected<true><<<dim3(top/64,heads/8,batch),dim3(32,2)>>>(scores,q,k,list,top,p);
        p.xStep=p.outStep;
        wm_attention_softmax<<<dim3(heads,batch),32>>>(ref,ref,nullptr,nullptr,p,nullptr);
        wm_attention_softmax_block<8><<<dim3(heads,batch),256>>>(scores,scores,p);
        p.outStep=p.groups=heads*width;
        wm_attention_mix<<<dim3(p.groups,batch),32>>>(want,ref,v,indices,p,nullptr);
        checkFlash<256,WM_SELECTED_KEYS>(want,q,k,v,list,params);
        for (bool decode : {false,true}) {
            if (decode) {
                wm_attention_mix_decode<WM_SELECTED_KEYS><<<dim3(p.groups/32,batch),dim3(32,8)>>>(mixed,ref,v,p,list);
            } else {
                wm_attention_mix_selected<true><<<dim3(heads/8,batch),dim3(32,2)>>>(mixed,scores,v,list,top,p);
            }
            check(cudaDeviceSynchronize());
            for (uint i=0;i<batch*heads*width;i++) {
                if (!(fabsf(mixed[i]-want[i])<1e-5f)) {
                    std::fprintf(stderr,"selected values pos=%u index=%u got=%g want=%g\n",pos,i,mixed[i],want[i]);
                    std::exit(1);
                }
            }
        }
    }
    for (auto b : {q,k,v,ranks,list,ref,scores,want,mixed,expected,baseline,iq,ik,iw}) check(cudaFree(b));
    std::printf("Mistral individual selection passes\n");
}

// Include complete blocks on either side of the budget, partial tails
// and repeated scores. Each mask needs one extra slot for the tail.
static void selectedBlocks() {
    constexpr uint batch=19, groups=WM_FUSED_LIMIT/4, slots=groups+1;
    auto q=alloc(batch*512,true), k=alloc(groups*128,true);
    auto a=alloc(batch*slots), b=alloc(batch*groups);
    auto ref=alloc(batch*slots), mask=alloc(batch*slots);
    for (uint pos : {2039u,3099u,16384u-batch,groups*4-batch}) {
        wm_params p={};
        p.position=pos; p.batch=batch; p.stride=WM_QWEN_BUDGET/4;
        p.headsPerKV=4; p.width=128; p.xStep=512; p.outStep=groups;
        uint count=(pos+batch)/4;
        wm_attention_index_score<<<dim3(count,batch),32>>>(a,q,k,nullptr,p,nullptr);
        wm_attention_index_warp<true><<<dim3((count+7)/8,(batch+3)/4),dim3(32,8)>>>(b,q,k,nullptr,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<batch;t++) {
            uint n=(pos+t+1)/4;
            if (n<=p.stride) continue;
            for (uint i=t*groups;i<t*groups+n;i++) {
                if (a[i]!=b[i]) {
                    std::fprintf(stderr,"block score pos=%u index=%u got=%g want=%g\n",pos+t,i,b[i],a[i]);
                    std::exit(1);
                }
                if (t%2) b[i]=t%3 ? float(rand()%8) : 0.f;
            }
        }
        p.xStep=groups; p.outStep=slots;
        wm_attention_select_blocks<<<dim3(1,batch),32>>>(ref,b,nullptr,nullptr,p,nullptr);
        wm_attention_select_radix<true><<<batch,256>>>(mask,b,p);
        wm_attention_select_radix<true,true><<<batch,256>>>(a,b,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<batch;t++) {
            uint rank=0;
            for (uint i=0;i<=(pos+t+1)/4;i++) {
                if (mask[t*slots+i]!=ref[t*slots+i] ||
                    (ref[t*slots+i] && a[t*slots+rank++]!=float(i*4))) {
                    std::fprintf(stderr,"block selection pos=%u index=%u differs\n",pos+t,i);
                    std::exit(1);
                }
            }
        }
    }
    for (auto buf : {q,k,a,b,ref,mask}) check(cudaFree(buf));
    std::printf("Qwen block selection passes\n");
}

// The tiled indexer refines only the scores that could change membership.
// Check its ordered output against the original reduction, including a
// cluster of nearly equal keys and Mistral's signed head weights.
template<bool Blocks>
static void matrixSelection() {
    cudaFuncAttributes attr;
    check(cudaFuncGetAttributes(&attr,wm_attention_index_matrix<Blocks>));
    if (attr.binaryVersion<80 || attr.ptxVersion<80) return;
    // One full group of 32 query tiles and one short group.
    constexpr uint batch=264, limit=WM_FUSED_LIMIT, ratio=Blocks ? 4 : 1;
    constexpr uint groups=limit/ratio, top=2048/ratio, pitch=top+(Blocks ? 1 : 0);
    auto q=alloc(batch*512,true), k=alloc(groups*128,true), w=alloc(batch*4,true);
    auto scores=alloc(batch*groups), reference=alloc(batch*pitch), list=alloc(batch*pitch);
    auto scratch=alloc((batch*4+groups)*128+256);
    for (uint pos : {2017u,limit-batch,16373u}) {
        if (pos==16373) {
            for (uint i=128;i<groups*128;i++) k[i]=k[i%128]+k[i]*1.e-6f;
            for (uint i=0;i<512;i++) q[i]=0.f;
        }
        wm_params p={};
        p.batch=batch; p.position=pos; p.width=128; p.stride=top;
        p.xStep=512; p.outStep=groups; p.wStep=p.headsPerKV=4;
        wm_params select=p;
        select.xStep=groups; select.outStep=pitch;
        uint n=(pos+batch)/ratio;
        wm_attention_index_warp<Blocks><<<dim3((n+7)/8,batch/4),dim3(32,8)>>>(scores,q,k,w,p);
        wm_attention_select_radix<Blocks,true><<<batch,256>>>(reference,scores,select);
        check(cudaMemset(scores,0,batch*groups*sizeof(float)));
        const uint2 *cutoffs=wm_index_prompt<Blocks>(nullptr,scores,q,k,w,p,n,(uint *)scratch,24<<20);
        wm_attention_select_radix<Blocks,true><<<batch,256>>>(list,scores,select,cutoffs);
        check(cudaDeviceSynchronize());
        // The all-zero query ties every candidate and must exceed the
        // shared shortlist. Other rows should exercise the fast path.
        if (pos==16373 && cutoffs[0].y) {
            std::fprintf(stderr,"expected a full cutoff scan for all tied scores\n");
            std::exit(1);
        }
        if (pos==limit-batch && std::none_of(cutoffs,cutoffs+batch,[](uint2 c){return c.y!=0;})) {
            std::fprintf(stderr,"expected at least one shared cutoff\n");
            std::exit(1);
        }
        for (uint t=0;t<batch;t++) {
            uint count=(pos+t+1)/ratio;
            if (!Blocks && count<=top) continue;
            for (uint i=0;i<std::min(count,top)+(Blocks ? 1 : 0);i++) {
                if (reference[t*pitch+i]!=list[t*pitch+i]) {
                    std::fprintf(stderr,"matrix selection blocks=%u pos=%u rank=%u got=%g want=%g\n",
                        Blocks,pos+t,i,list[t*pitch+i],reference[t*pitch+i]);
                    std::exit(1);
                }
            }
        }
    }
    if (!Blocks) {
        // Isolate head order and rounding before refinement. One nonzero
        // BF16 input per row makes the individual dot products exact.
        constexpr uint rows=8, keys=67;
        std::fill(q,q+rows*512,0.f);
        std::fill(k,k+keys*128,0.f);
        for (uint i=0;i<keys;i++) k[128*i]=(int(i%19)-3)*0.125f;
        for (uint i=0;i<rows*4;i++) {
            q[128*i]=(i+1)*0.25f;
            w[i]=((i%3) ? -1.f : 1.f)/(i+3.f);
        }
        wm_params p={};
        p.batch=rows; p.position=keys-rows; p.stride=4; p.outStep=keys; p.wStep=4;
        auto packed=reinterpret_cast<uint4 *>(scratch);
        auto bounds=scratch+(rows*4+keys)*128;
        wm_attention_index_pack<<<256,dim3(32,8)>>>(packed,bounds,q,k,rows*4,keys);
        wm_attention_index_matrix<false><<<dim3(1,2),dim3(32,4)>>>(scores,packed,packed+rows*4*32,w,p);
        check(cudaDeviceSynchronize());
        for (uint t=0;t<rows;t++) for (uint i=0;i<=p.position+t;i++) {
            volatile float v[4];
            for (uint h=0;h<4;h++) {
                uint j=t*4+h;
                v[h]=std::max(0.f,q[128*j]*k[128*i])*w[j];
            }
            if (scores[t*keys+i]!=(v[0]+v[1])+(v[2]+v[3])) {
                std::fprintf(stderr,"Mistral head reduction differs at query %u key %u\n",t,i);
                std::exit(1);
            }
        }
    }
    for (auto b : {q,k,w,scores,reference,list,scratch}) check(cudaFree(b));
    std::printf("Matrix selection blocks=%u passes\n",Blocks);
}

// Pack the same layout used by the model. Split the launches to stay
// below the grid.y limit and exercise nonzero cache positions.
template<uint Bits>
static float *blockCache(uint rows,uint stride) {
    auto data=alloc(rows*stride,true);
    if (!Bits) return data;
    auto packed=alloc(rows*(stride/32)*(Bits+1));
    wm_params p={};
    p.stride=p.xStep=stride;
    p.kvBits=Bits;
    for (uint pos=0;pos<rows;pos+=32768) {
        p.position=pos;
        p.batch=std::min(rows-pos,32768u);
        wm_kv_pack<<<dim3(stride/32,p.batch),32>>>(packed,data+pos*stride,nullptr,nullptr,p,nullptr);
    }
    check(cudaFree(data));
    return packed;
}

template<uint Bits>
static int compactAttention() {
    constexpr uint batch=35,heads=16,width=256,kv=512;
    constexpr uint maxKeys=WM_FUSED_LIMIT, groups=maxKeys/4+1;
    auto q=alloc(batch*heads*width,true), k=blockCache<Bits>(maxKeys,kv), v=blockCache<Bits>(maxKeys,kv);
    auto x=alloc(batch*heads*maxKeys), mask=alloc(batch*groups), list=alloc(batch*groups);
    auto dense=alloc(batch*heads*width), sparse=alloc(batch*heads*width);
    const uint compactWidth=heads*WM_QWEN_COMPACT;
    auto compact=alloc(batch*compactWidth);
    for (uint pos : {2048u,3099u,8192u-batch,maxKeys-batch}) {
        for (uint t=0;t<batch;t++) {
            uint count=(pos+t+1)/4;
            float *row=mask+t*groups;
            for (uint i=0;i<count;i++) row[i]=i<512 ? 1.f : 0.f;
            for (uint i=1;i<count;i++) {
                uint j=rand()%(i+1);
                float tmp=row[i]; row[i]=row[j]; row[j]=tmp;
            }
            row[count]=1.f;
            uint rank=0;
            for (uint i=0;i<=count;i++) if (row[i]) list[t*groups+rank++]=float(i*4);
        }
        wm_params s={};
        s.position=pos; s.batch=batch; s.width=width; s.groups=heads;
        s.xStep=heads*width; s.outStep=heads*maxKeys; s.wStep=groups;
        s.stride=kv; s.headsPerKV=8; s.indexed=WM_BLOCK_MASK; s.kvBits=Bits;
        wm_op score={};
        score.kind=ATTENTION_SCORE;
        score.groups=heads;
        score.params=s;
        s=wm_batch(&score,pos,batch);
        if (s.outStep!=heads*(pos+batch)) {
            std::fprintf(stderr,"wrong attention pitch %u for position %u\n",s.outStep,pos);
            return 1;
        }
        wm_params norm=s, mix=s;
        norm.xStep=mix.xStep=s.outStep;
        mix.groups=mix.outStep=heads*width;
        dim3 rows(heads,batch), tiles(heads/8,batch);
        wm_attention_score_prefill<<<dim3((pos+batch+63)/64,heads,(batch+31)/32),128>>>(x,q,k,mask,s);
        // The tiled reference holds at most 32 values per thread.
        if (pos+batch<=8192)
            wm_attention_softmax_block<32><<<rows,256>>>(x,x,norm);
        else
            wm_attention_softmax<<<rows,32>>>(x,x,nullptr,nullptr,norm,nullptr);
        wm_attention_mix_prefill<<<dim3(mix.groups/128,(batch+7)/8),32>>>(dense,x,v,mix);
        s.outStep=norm.xStep=norm.outStep=mix.xStep=compactWidth;
        wm_attention_score_selected<false,Bits><<<dim3(33,heads/8,batch),dim3(32,2)>>>(compact,q,k,list,groups,s);
        wm_attention_softmax_block<9,true><<<rows,256>>>(compact,compact,norm,list,groups);
        wm_attention_mix_selected<false,Bits><<<tiles,dim3(32,2)>>>(sparse,compact,v,list,groups,mix);
        check(cudaDeviceSynchronize());
        for (uint i=0;i<batch*heads*width;i++) {
            if (sparse[i]!=dense[i]) {
                std::fprintf(stderr,"attention KV%u pos=%u index=%u got=%g want=%g\n",Bits,pos,i,sparse[i],dense[i]);
                return 1;
            }
        }
        if (!Bits) checkFlash<256,WM_BLOCK_MASK>(dense,q,k,v,list,s);
        // Decode and speculative verification use a different reduction
        // order from prompt batches. Compare all four possible tails.
        constexpr uint n=4;
        dim3 decode(heads,n), channels(mix.groups/32,n);
        s.outStep=norm.xStep=norm.outStep=mix.xStep=heads*(pos+n);
        wm_attention_score<<<dim3(s.outStep,n),32>>>(x,q,k,(const uint *)mask,s,nullptr);
        wm_attention_softmax<<<decode,32>>>(x,x,nullptr,nullptr,norm,nullptr);
        wm_attention_mix_decode<<<channels,dim3(32,8)>>>(dense,x,v,mix);
        s.outStep=norm.xStep=norm.outStep=mix.xStep=compactWidth;
        wm_attention_score_blocks<Bits><<<dim3(513,heads/8,n),dim3(32,4)>>>(compact,q,k,list,s);
        wm_attention_softmax_block<9,true><<<decode,256>>>(compact,compact,norm,list,groups);
        wm_attention_mix_decode<WM_COMPACT_BLOCKS><<<channels,dim3(32,8)>>>(sparse,compact,v,mix,list);
        check(cudaDeviceSynchronize());
        for (uint i=0;i<n*heads*width;i++) {
            if (sparse[i]!=dense[i]) {
                std::fprintf(stderr,"decode KV%u pos=%u index=%u got=%g want=%g\n",Bits,pos,i,sparse[i],dense[i]);
                return 1;
            }
        }
        std::printf("compact attention KV%u pos=%u passes\n",Bits ? Bits : 32,pos);
    }
    for (auto b : {q,k,v,x,mask,list,dense,sparse,compact}) check(cudaFree(b));
    return 0;
}

int main() {
    museAttention();
    museLongPrompt();
    longSoftmax();
    museDecode();
    museTree();
    selectedBlocks();
    selectedKeys();
    matrixSelection<true>();
    matrixSelection<false>();
    groupedScores();
    inklingAttention();
    return compactAttention<0>() || compactAttention<8>() || compactAttention<4>();
}
