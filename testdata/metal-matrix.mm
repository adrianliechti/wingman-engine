// Optional hardware probe. This is independent of the inference build.
// Run with the local CPU target and the macOS 27 SDK for Metal 4.1.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#ifdef __ARM_FEATURE_SME
#include <arm_sme.h>

// Use four disjoint ZA tiles. Each outer product accumulates 1, 2 or
// 4 pairs per output element, depending on the width of the operands.
__arm_new("za") __arm_locally_streaming static void outerProducts(float rows[3][64], int32_t *integers) {
    svzero_za();
    svbool_t all = svptrue_b8();
    svmopa_za32_f32_m(0, all, all, svdup_f32(2), svdup_f32(3));
    svmopa_za32_f16_m(1, all, all, svdup_f16(2), svdup_f16(3));
    svmopa_za32_bf16_m(2, all, all, svdup_bf16(2), svdup_bf16(3));
    svmopa_za32_s8_m(3, all, all, svdup_s8(2), svdup_s8(3));
    svst1_hor_za32(0, 0, all, rows[0]);
    svst1_hor_za32(1, 0, all, rows[1]);
    svst1_hor_za32(2, 0, all, rows[2]);
    svst1_hor_za32(3, 0, all, integers);
}
#endif

// Each SIMD group writes a separate 16x16 tile. The two 16x512 inputs
// are shared by all groups to isolate matrix throughput from weight I/O.
static const char *source = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using A=WM_LEFT;
using B=WM_RIGHT;
using D=WM_RESULT;

kernel void multiply(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                     device D *dst [[buffer(2)]], device uchar *scales [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int n=16, k=512;
    dst+=(4*g+sg)*n*n;
    constexpr auto desc=tensor_ops::matmul2d_descriptor(n,n,k,false,true);
    tensor_ops::matmul2d<desc,execution_simdgroup> op;
    using Size=dextents<int,2>;
    using Left=tensor<device A,Size,tensor_inline>;
    Left x((Left::data_handle_type)a,Size{k,n},array<int,2>{1,k});
#if MX
    using Plane=tensor_blockwise<tensor_plane_scales,device metal_fp8_ue8m0_format,32,1>;
    using Right=tensor<device B,Size,tensor_inline,Plane>;
    Right y((Right::data_handle_type)b,Size{k,n},array<int,2>{1,k},Plane(scales));
#else
    using Right=tensor<device B,Size,tensor_inline>;
    Right y((Right::data_handle_type)b,Size{k,n},array<int,2>{1,k});
#endif
    auto z=tensor(dst,Size{n,n},array<int,2>{1,n});
    op.run(x,y,z);
}
)metal";

struct Format {
    const char *name;
    unsigned bits, one;
};
constexpr Format f32{"float", 32, 0x3f800000}, f16{"half", 16, 0x3c00}, bf16{"bfloat", 16, 0x3f80},
    i8{"int8_t", 8, 1}, i4{"int4b_format", 4, 1}, u4{"uint4b_format", 4, 1}, i2{"int2b_format", 2, 1},
    fp4{"metal_fp4_e2m1_format", 4, 2}, e4{"metal_fp8_e4m3_format", 8, 0x38},
    e5{"metal_fp8_e5m2_format", 8, 0x3c};
struct Trial {
    Format a, b;
    bool integer = false, mx = false;
};
constexpr Trial trials[] = {{f32, f32}, {f16, f16}, {bf16, bf16}, {i8, i8, true}, {i8, i4, true},
                            {f16, i4},  {f16, u4},  {f16, i2},    {f16, fp4},     {f16, fp4, false, true},
                            {fp4, fp4}, {e4, e4},   {e5, e5}};

// Pack a different periodic pattern of ones and zeroes in each row.
static id<MTLBuffer> input(id<MTLDevice> device, Format f, int seed) {
    auto b = [device newBufferWithLength:16 * 512 * f.bits / 8 options:MTLResourceStorageModeShared];
    memset(b.contents, 0, b.length);
    auto data = static_cast<uint32_t *>(b.contents);
    for (unsigned i = 0; i < 16 * 512; i++) {
        if ((i % 512 + seed) % (i / 512 + 2)) data[i * f.bits / 32] |= f.one << (i * f.bits % 32);
    }
    return b;
}

static bool run(id<MTLDevice> device, id<MTLCommandQueue> queue, Trial t) {
    constexpr int groups = 4096, repeats = 8, elements = groups * 4 * 16 * 16;
    auto a = input(device, t.a, 0), b = input(device, t.b, 1);
    auto dst = [device newBufferWithLength:elements * 4 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0xff, dst.length);
    auto scales = [device newBufferWithLength:16 * 512 / 32 options:MTLResourceStorageModeShared];
    memset(scales.contents, 128, scales.length); // E8M0 exponent 128 represents 2
    NSString *code = [NSString
        stringWithFormat:@"#define WM_LEFT %s\n#define WM_RIGHT %s\n#define WM_RESULT %s\n#define MX %d\n%s",
                         t.a.name, t.b.name, t.integer ? "int" : "float", t.mx, source];
    auto options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_1;
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:code options:options error:&error];
    auto func = [lib newFunctionWithName:@"multiply"];
    auto pipe = func ? [device newComputePipelineStateWithFunction:func error:&error] : nil;
    printf("%s x %s%s  ", t.a.name, t.b.name, t.mx ? " E8M0" : "");
    if (!pipe || pipe.threadExecutionWidth != 32 || pipe.maxTotalThreadsPerThreadgroup < 128) {
        fprintf(stderr, "unsupported %s\n", error ? error.localizedDescription.UTF8String : "threadgroup size");
        return false;
    }
    double time[7];
    for (int i = -1; i < 7; i++) {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBuffer:scales offset:0 atIndex:3];
        for (int j = 0; j < repeats; j++)
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error || cmd.GPUEndTime <= cmd.GPUStartTime) {
            fprintf(stderr, "GPU execution or timing failed\n");
            return false;
        }
        if (i >= 0) time[i] = cmd.GPUEndTime - cmd.GPUStartTime;
    }
    // The right operand is transposed. Check all tiles, including the
    // E8M0 block scale and the FP32 or INT32 destination type.
    int expected[256] = {};
    for (int i = 0; i < 256; i++)
        for (int k = 0; k < 512; k++)
            if (k % (i / 16 + 2) && (k + 1) % (i % 16 + 2)) expected[i] += t.mx ? 2 : 1;
    for (int i = 0; i < elements; i++) {
        float got = t.integer ? static_cast<int *>(dst.contents)[i] : static_cast<float *>(dst.contents)[i];
        if (got != expected[i % 256]) {
            fprintf(stderr, "index %d got %g expected %d\n", i, got, expected[i % 256]);
            return false;
        }
    }
    std::sort(time, time + 7);
    printf("%.2f TOP/s\n", 2. * elements * 512 * repeats / time[3] / 1e12);
    return true;
}

int main() {
    @autoreleasepool {
#ifdef __ARM_FEATURE_SME
        float rows[3][64] = {};
        int32_t integers[64] = {};
        outerProducts(rows, integers);
        for (unsigned i = 0; i < svcntsw(); i++) {
            if (rows[0][i] != 6 || rows[1][i] != 12 || rows[2][i] != 12 || integers[i] != 24) return 1;
        }
        printf("CPU SME %u bits, FP32, FP16, BF16 and INT8 outer products passed\n", unsigned(8 * svcntsb()));
#endif
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        if (!queue) return 1;
        printf("%s %s Apple9=%d Apple10=%d Metal4=%d group memory=%lu\n", device.name.UTF8String,
               device.architecture.name.UTF8String, [device supportsFamily:MTLGPUFamilyApple9],
               [device supportsFamily:MTLGPUFamilyApple10], [device supportsFamily:MTLGPUFamilyMetal4],
               device.maxThreadgroupMemoryLength);
        bool ok = true;
        for (Trial t : trials) @autoreleasepool {
                ok &= run(device, queue, t);
            }
        return ok ? 0 : 1;
    }
}
