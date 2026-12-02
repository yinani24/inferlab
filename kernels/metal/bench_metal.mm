// Benchmark + correctness check for kernels/metal/attention.metal.
//
// Compiles the Metal source at runtime (no Xcode needed), runs every kernel
// on random fp16 data, compares against the CPU reference, and reports time,
// effective bandwidth, and % of peak memory bandwidth.
//
//   bench_metal [--src kernels/metal/attention.metal] [--peak-gbs 120]
//               [--iters 20] [--target-tgs 160] [--shape B,L ...] [--md out.md]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "attention_ref.hpp"

using inferlab::Shape;
using half_t = _Float16;

namespace {

constexpr int HQ = 32, HKV = 8, D = 128;  // Qwen3-8B attention heads
constexpr int NSG = 8;                     // must match attention.metal
constexpr float TOL = 3e-3f;               // fp16 output, values in [-1, 1]

struct Params {  // must match attention.metal
    uint32_t B, Hq, Hkv, L;
    float scale;
    uint32_t chunk, splits, pad;
};

struct Options {
    std::string src = "kernels/metal/attention.metal";
    std::string md;
    double peak_gbs = 120.0;
    int iters = 20;
    int target_tgs = 160;
    std::vector<std::pair<int, int>> shapes;  // (B, L)
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--src") o.src = next();
        else if (a == "--md") o.md = next();
        else if (a == "--peak-gbs") o.peak_gbs = std::stod(next());
        else if (a == "--iters") o.iters = std::stoi(next());
        else if (a == "--target-tgs") o.target_tgs = std::stoi(next());
        else if (a == "--shape") {
            std::string v = next();
            auto comma = v.find(',');
            o.shapes.push_back({std::stoi(v.substr(0, comma)), std::stoi(v.substr(comma + 1))});
        } else { std::fprintf(stderr, "unknown flag %s\n", a.c_str()); std::exit(2); }
    }
    if (o.shapes.empty()) o.shapes = {{8, 4096}, {1, 32768}, {32, 1024}};
    return o;
}

id<MTLBuffer> make_buffer(id<MTLDevice> dev, size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) { std::fprintf(stderr, "failed to allocate %zu bytes\n", bytes); std::exit(1); }
    return b;
}

void fill_random(half_t* p, size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < n; ++i) p[i] = half_t(dist(rng));
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        Options opt = parse(argc, argv);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "no Metal device\n"); return 1; }

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(opt.src.c_str())
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "cannot read %s\n", opt.src.c_str()); return 1; }
        MTLCompileOptions* copts = [MTLCompileOptions new];
        copts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:copts error:&err];
        if (!lib) { std::fprintf(stderr, "compile failed:\n%s\n", err.localizedDescription.UTF8String); return 1; }

        auto pipeline = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) { std::fprintf(stderr, "missing kernel %s\n", name); std::exit(1); }
            NSError* e = nil;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!ps) { std::fprintf(stderr, "pipeline %s: %s\n", name, e.localizedDescription.UTF8String); std::exit(1); }
            return ps;
        };
        id<MTLComputePipelineState> v0 = pipeline("attn_v0_naive"), v1 = pipeline("attn_v1_simd"),
                                    v2 = pipeline("attn_v2_gqa"), v3 = pipeline("attn_v3_split"),
                                    v3r = pipeline("attn_v3_reduce"), v4a = pipeline("attn_v4_unroll2"),
                                    v4b = pipeline("attn_v4_unroll4"), bw = pipeline("bw_read");
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // Achievable bandwidth: stream a 256 MB buffer (far larger than any cache).
        double ceiling_gbs = 0;
        {
            const size_t bytes = size_t(256) << 20;
            const uint32_t n4 = uint32_t(bytes / 16), threads = 64 * 1024;
            id<MTLBuffer> X = make_buffer(dev, bytes), out = make_buffer(dev, threads * 4);
            std::memset(X.contents, 1, bytes);
            for (int rep = 0; rep < 2; ++rep) {  // first pass warms up
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:bw];
                [e setBuffer:X offset:0 atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e setBytes:&n4 length:4 atIndex:2];
                for (int i = 0; i < opt.iters; ++i)
                    [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ceiling_gbs = bytes / ((cb.GPUEndTime - cb.GPUStartTime) / opt.iters) / 1e9;
            }
        }

        std::string md = "| shape (B, L) | KV MB | kernel | time µs | GB/s | % of spec | % of measured ceiling | max err | ok |\n"
                         "|---|---|---|---|---|---|---|---|---|\n";
        std::printf("device: %s, spec %.0f GB/s, measured streaming-read ceiling %.1f GB/s\n",
                    dev.name.UTF8String, opt.peak_gbs, ceiling_gbs);
        bool all_ok = true;

        for (auto [B, L] : opt.shapes) {
            Shape s{B, HQ, HKV, L, D};
            id<MTLBuffer> bQ = make_buffer(dev, s.q_elems() * 2), bK = make_buffer(dev, s.kv_elems() * 2),
                          bV = make_buffer(dev, s.kv_elems() * 2), bO = make_buffer(dev, s.q_elems() * 2);
            fill_random((half_t*)bQ.contents, s.q_elems(), 1);
            fill_random((half_t*)bK.contents, s.kv_elems(), 2);
            fill_random((half_t*)bV.contents, s.kv_elems(), 3);

            std::vector<float> ref(s.q_elems());
            inferlab::decode_attention_ref(s, (half_t*)bQ.contents, (half_t*)bK.contents,
                                           (half_t*)bV.contents, ref.data());

            // split-K sizing: enough threadgroups to fill the GPU, at least 256 keys each
            const int pairs = B * HKV;
            int splits = std::max(1, (opt.target_tgs + pairs - 1) / pairs);
            splits = std::min(splits, std::max(1, L / 256));
            const int chunk = (L + splits - 1) / splits;
            splits = (L + chunk - 1) / chunk;
            Params p{uint32_t(B), HQ, HKV, uint32_t(L), s.scale(), uint32_t(chunk), uint32_t(splits), 0};
            const size_t slots = size_t(B) * HQ * splits;
            id<MTLBuffer> bPm = make_buffer(dev, slots * 4), bPl = make_buffer(dev, slots * 4),
                          bPacc = make_buffer(dev, slots * D * 4);

            auto bind = [&](id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bO offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:bPm offset:0 atIndex:5];
                [enc setBuffer:bPl offset:0 atIndex:6];
                [enc setBuffer:bPacc offset:0 atIndex:7];
            };
            const MTLSize tg256 = MTLSizeMake(NSG * 32, 1, 1);
            struct Kernel { std::string name; std::function<void(id<MTLComputeCommandEncoder>)> enc; };
            std::vector<Kernel> kernels = {
                {"v0_naive", [&](id<MTLComputeCommandEncoder> e) {
                     [e setComputePipelineState:v0];
                     [e dispatchThreads:MTLSizeMake(B * HQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                 }},
                {"v1_simd", [&](id<MTLComputeCommandEncoder> e) {
                     [e setComputePipelineState:v1];
                     [e dispatchThreadgroups:MTLSizeMake(B * HQ, 1, 1) threadsPerThreadgroup:tg256];
                 }},
                {"v2_gqa", [&](id<MTLComputeCommandEncoder> e) {
                     [e setComputePipelineState:v2];
                     [e dispatchThreadgroups:MTLSizeMake(B * HKV, 1, 1) threadsPerThreadgroup:tg256];
                 }},
            };
            auto split_kernel = [&](std::string name, id<MTLComputePipelineState> ps) {
                return Kernel{name + "(" + std::to_string(splits) + ")", [&, ps](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps];
                    [e dispatchThreadgroups:MTLSizeMake(B * HKV * splits, 1, 1) threadsPerThreadgroup:tg256];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:v3r];
                    [e dispatchThreadgroups:MTLSizeMake(B * HQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }};
            };
            kernels.push_back(split_kernel("v3_split", v3));
            kernels.push_back(split_kernel("v4_unroll2", v4a));
            kernels.push_back(split_kernel("v4_unroll4", v4b));

            auto run = [&](const Kernel& k, int n) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                bind(enc);
                for (int i = 0; i < n; ++i) k.enc(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) { std::fprintf(stderr, "%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); std::exit(1); }
                return (cb.GPUEndTime - cb.GPUStartTime) / n;
            };

            const double kv_mb = s.kv_elems() * 2 * 2 / 1e6;
            std::printf("\nB=%d L=%d  (KV cache %.0f MB, %d splits of %d keys for v3)\n", B, L, kv_mb, splits, chunk);
            std::printf("  %-16s %10s %9s %8s %8s %10s\n", "kernel", "time µs", "GB/s", "% spec", "% ceil", "max err");
            for (const auto& k : kernels) {
                std::memset(bO.contents, 0, s.q_elems() * 2);
                double once = run(k, 1);  // warm-up + correctness run
                std::vector<float> out(s.q_elems());
                for (size_t i = 0; i < out.size(); ++i) out[i] = float(((half_t*)bO.contents)[i]);
                const float e = inferlab::max_abs_diff(out.data(), ref.data(), out.size());
                const bool ok = e < TOL;
                all_ok &= ok;
                const int n = once > 0.05 ? 2 : opt.iters;  // naive kernel is slow: fewer reps
                const double t = run(k, n);
                const double gbs = s.ideal_bytes(2) / t / 1e9;
                const double pct = 100.0 * gbs / opt.peak_gbs, pct_ceil = 100.0 * gbs / ceiling_gbs;
                std::printf("  %-16s %10.1f %9.1f %7.1f%% %7.1f%% %10.2e %s\n", k.name.c_str(), t * 1e6, gbs, pct,
                            pct_ceil, e, ok ? "" : "FAIL");
                char row[256];
                std::snprintf(row, sizeof row, "| %d, %d | %.0f | %s | %.1f | %.1f | %.1f%% | %.1f%% | %.1e | %s |\n",
                              B, L, kv_mb, k.name.c_str(), t * 1e6, gbs, pct, pct_ceil, e, ok ? "yes" : "**no**");
                md += row;
            }
        }
        if (!opt.md.empty()) {
            FILE* f = std::fopen(opt.md.c_str(), "w");
            if (f) {
                std::fprintf(f, "Device: %s. Spec bandwidth %.0f GB/s, measured streaming-read ceiling %.1f GB/s.\n"
                                "Heads %d query / %d KV, head dim %d, fp16 inputs, fp32 accumulation.\n\n%s",
                             dev.name.UTF8String, opt.peak_gbs, ceiling_gbs, HQ, HKV, D, md.c_str());
                std::fclose(f);
                std::printf("\nwrote %s\n", opt.md.c_str());
            }
        }
        std::printf(all_ok ? "\nall kernels match the reference\n" : "\nSOME KERNELS FAILED\n");
        return all_ok ? 0 : 1;
    }
}
