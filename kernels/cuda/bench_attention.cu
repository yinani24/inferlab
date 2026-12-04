// Benchmark + verify the CUDA decode attention kernels (Qwen3-4B heads: 32 query, 8 KV, dim 128).
//
//   nvcc -O3 -std=c++17 -arch=sm_75 -Ikernels/common kernels/cuda/bench_attention.cu -o bench_attention
//   ./bench_attention                         # shapes (8,4096) (1,32768) (32,1024): 134 MB KV each
//   ./bench_attention --shape 4,8192 --iters 50 --md results/attention-cuda-T4.md
//   ./bench_attention --kv-file kv/layer18.kvd   # real Qwen3 Q/K/V (notebooks/dump_qwen3_kv.py)
//
// Same shapes as the Metal bench, so M4 and T4 compare directly. Every kernel
// is checked against the CPU reference (fp16 kernels against fp16 attention,
// the int8-cache kernel against attention on the dequantized int8 cache), then
// timed. "36 layers" = time x 36: attention's share of one decode step.
// Random data is uniform; a --kv-file case runs the same kernels on real K/V
// (outliers, peaky attention), which is where int8 error is meaningful.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "attention_kernels.cuh"
#include "attention_tc.cuh"
#include "attention_ref.hpp"
#include "common.cuh"
#include "gemv_ref.hpp"  // half <-> float
#include "kv_file.hpp"

using namespace inferlab;

constexpr int HQ = 32, HKV = 8, LAYERS = 36;
static_assert(HQ / HKV == attn::G, "kernels are compiled for 4 query heads per KV head");

struct Opts {
    std::vector<std::pair<int, int>> shapes;  // (B, L)
    std::vector<std::string> kv_files;        // real Q/K/V captured from the model
    int iters = 20;
    int target_blocks = 320;  // v3+: aim for this many blocks (2 waves of 4 x 40 SMs)
    double peak_gbs = 320;
    std::string md;
};

static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--shape") {
            std::string v = next();
            size_t c = v.find(',');
            o.shapes.push_back({std::atoi(v.substr(0, c).c_str()), std::atoi(v.substr(c + 1).c_str())});
        } else if (a == "--kv-file") o.kv_files.push_back(next());
        else if (a == "--iters") o.iters = std::atoi(next().c_str());
        else if (a == "--target-blocks") o.target_blocks = std::atoi(next().c_str());
        else if (a == "--peak-gbs") o.peak_gbs = std::atof(next().c_str());
        else if (a == "--md") o.md = next();
        else { std::fprintf(stderr, "unknown flag %s\n", a.c_str()); std::exit(2); }
    }
    if (o.shapes.empty() && o.kv_files.empty()) o.shapes = {{8, 4096}, {1, 32768}, {32, 1024}};
    return o;
}

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct Rng {
    uint64_t s;
    float next(float a) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return a * (float(uint32_t(s >> 40)) / float(1u << 24) * 2.f - 1.f);
    }
};

struct Row {
    std::string shape, kernel, idea;
    double us, gbs, pct, err, err_vs_fp16;
    bool ok, int8;
};

int main(int argc, char** argv) {
    Opts opt = parse(argc, argv);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const double ceiling = measure_ceiling(size_t(256) << 20);
    std::printf("device %s, %d SMs; bandwidth ceiling %.0f GB/s (%.0f%% of %.0f spec)\n", prop.name,
                prop.multiProcessorCount, ceiling, 100 * ceiling / opt.peak_gbs, opt.peak_gbs);

    std::vector<Row> rows;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int D = attn::D;

    // cases: random shapes, then real K/V files
    struct Case { std::string name, file; int B, L; };
    std::vector<Case> cases;
    for (const auto& sh : opt.shapes)
        cases.push_back({"B=" + std::to_string(sh.first) + ", L=" + std::to_string(sh.second), "", sh.first, sh.second});
    for (const auto& f : opt.kv_files) cases.push_back({base_name(f), f, 0, 0});

    for (const Case& cs : cases) {
        KvFile kv;
        if (!cs.file.empty()) {
            kv = read_kv_file(cs.file);
            if (kv.Hq != HQ || kv.Hkv != HKV || kv.D != D) {
                std::fprintf(stderr, "%s: kernels are compiled for %d/%d heads of dim %d\n", cs.file.c_str(), HQ, HKV, D);
                return 2;
            }
        }
        const int B = cs.file.empty() ? cs.B : kv.B, L = cs.file.empty() ? cs.L : kv.L;
        const Shape s{B, HQ, HKV, L, D};
        const size_t kvrows = s.kv_elems() / D;
        const std::string shape_name = cs.file.empty() ? cs.name : cs.name + " (B=" + std::to_string(B) + ", L=" + std::to_string(L) + ")";
        std::printf("\n== %s: KV cache %.0f MB (fp16), building inputs + CPU reference...\n", shape_name.c_str(),
                    2.0 * 2 * s.kv_elems() / 1e6);
        fflush(stdout);

        // inputs, rounded to half so CPU and GPU see identical numbers
        std::vector<uint16_t> Qh, Kh, Vh;
        std::vector<float> Qf, Kf, Vf;
        auto widen = [](const std::vector<uint16_t>& h, std::vector<float>& f) {
            f.resize(h.size());
            for (size_t i = 0; i < h.size(); ++i) f[i] = half_to_float(h[i]);
        };
        if (cs.file.empty()) {
            Rng rng{0x9e3779b97f4a7c15ull + uint64_t(B) * 131 + L};
            auto make = [&](size_t n, float a, std::vector<uint16_t>& h) {
                h.resize(n);
                for (auto& x : h) x = float_to_half(rng.next(a));
            };
            make(s.q_elems(), 1.7f, Qh);  // ~unit variance: scores spread enough for a peaky softmax
            make(s.kv_elems(), 1.7f, Kh);
            make(s.kv_elems(), 1.0f, Vh);
        } else {
            Qh = std::move(kv.Q), Kh = std::move(kv.K), Vh = std::move(kv.V);
        }
        widen(Qh, Qf);
        widen(Kh, Kf);
        widen(Vh, Vf);

        std::vector<int8_t> Kq(s.kv_elems()), Vq(s.kv_elems());
        std::vector<float> Ks(kvrows), Vs(kvrows), Kd(s.kv_elems()), Vd(s.kv_elems());
        quantize_kv8(Kf.data(), kvrows, D, Kq.data(), Ks.data());
        quantize_kv8(Vf.data(), kvrows, D, Vq.data(), Vs.data());
        dequantize_kv8(Kq.data(), Ks.data(), kvrows, D, Kd.data());
        dequantize_kv8(Vq.data(), Vs.data(), kvrows, D, Vd.data());

        std::vector<float> ref16(s.q_elems()), ref8(s.q_elems());
        decode_attention_online(s, Qf.data(), Kf.data(), Vf.data(), ref16.data());
        decode_attention_online(s, Qf.data(), Kd.data(), Vd.data(), ref8.data());

        half* dQ = reinterpret_cast<half*>(upload(Qh));
        half* dK = reinterpret_cast<half*>(upload(Kh));
        half* dV = reinterpret_cast<half*>(upload(Vh));
        int8_t* dKq = upload(Kq);
        int8_t* dVq = upload(Vq);
        float* dKs = upload(Ks);
        float* dVs = upload(Vs);
        float* dO;
        CUDA_CHECK(cudaMalloc(&dO, s.q_elems() * sizeof(float)));

        // split sizing for v3+: enough blocks to fill the GPU, at least 256 keys per split
        const int pairs = B * HKV;
        int splits = std::max(1, (opt.target_blocks + pairs - 1) / pairs);
        splits = std::min(splits, std::max(1, L / 256));
        const int chunk = (L + splits - 1) / splits;
        splits = (L + chunk - 1) / chunk;
        const attn::Params p{B, HQ, HKV, L, s.scale(), chunk, splits};
        const size_t slots = size_t(B) * HQ * splits;
        float *dPm, *dPl;
        float4* dPacc;
        CUDA_CHECK(cudaMalloc(&dPm, slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dPl, slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dPacc, slots * D * sizeof(float)));
        unsigned* dCnt;  // v9_fuse: per-(seq, KV head) arrival counters, reset by the kernel itself
        CUDA_CHECK(cudaMalloc(&dCnt, pairs * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(dCnt, 0, pairs * sizeof(unsigned)));
        std::printf("   v3+: %d splits of %d keys -> %d blocks\n", splits, chunk, pairs * splits);

        const double bytes16 = double(s.ideal_bytes(2)) + 2.0 * s.q_elems();  // O written as float
        const double bytes8 = 2.0 * s.q_elems() + 2.0 * s.kv_elems() + 2.0 * kvrows * 4 + 4.0 * s.q_elems();

        struct K {
            std::string name, idea;
            bool int8;
            std::function<void()> run;
        };
        const int T = attn::THREADS;
        auto reduce = [&] { attn::attn_reduce<<<B * HQ, 32>>>(p, dPm, dPl, dPacc, dO); };
        auto reduce2 = [&] { attn::attn_reduce_log2<<<B * HQ, 32>>>(p, dPm, dPl, dPacc, dO); };
        const std::string sp = "(" + std::to_string(splits) + ")";
        std::vector<K> kernels = {
            {"v0_naive", "thread per (seq, q head)", false,
             [&] { attn::attn_v0_naive<<<(B * HQ + 127) / 128, 128>>>(dQ, dK, dV, dO, p); }},
            {"v1_warp", "block per q head; lanes split dims, warps split keys", false,
             [&] { attn::attn_v1_warp<<<B * HQ, T>>>(dQ, dK, dV, dO, p); }},
            {"v2_gqa", "block per KV head: each row read once for 4 q heads", false,
             [&] { attn::attn_v2_gqa<<<B * HKV, T>>>(dQ, dK, dV, dO, p); }},
            {"v3_split" + sp, "v2 + sequence split across blocks, then merge", false,
             [&] { attn::attn_split<half, 1><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc); reduce(); }},
            {"v4_unroll2" + sp, "v3 + 2 rows in flight per warp", false,
             [&] { attn::attn_split<half, 2><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc); reduce(); }},
            {"v4_unroll4" + sp, "v3 + 4 rows in flight per warp", false,
             [&] { attn::attn_split<half, 4><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc); reduce(); }},
            {"v5_int8kv" + sp, "v4 (4 rows in flight) on an int8 KV cache", true,
             [&] { attn::attn_split<int8_t, 4><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc); reduce(); }},
            {"v6_tile" + sp, "v3 + softmax max updated once per 4-row tile, ex2", false,
             [&] { attn::attn_tile<half, false, false><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc); reduce2(); }},
            {"v6_tile_int8" + sp, "v6 on the int8 cache", true,
             [&] { attn::attn_tile<int8_t, false, false><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc); reduce2(); }},
            {"v7_xred" + sp, "v6 + one butterfly sums all 16 dots: 16 shuffles not 80", false,
             [&] { attn::attn_tile<half, true, false><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc); reduce2(); }},
            {"v7_xred_int8" + sp, "v7 on the int8 cache", true,
             [&] { attn::attn_tile<int8_t, true, false><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc); reduce2(); }},
            {"v8_cvt_int8" + sp, "v7 int8 + byte-permute int8->float (no I2F)", true,
             [&] { attn::attn_tile<int8_t, true, true><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc); reduce2(); }},
            {"v9_pf" + sp, "v7 + prefetch next tile during this tile's math", false,
             [&] { attn::attn_v9<half, true, false><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc, dO, dCnt); reduce2(); }},
            {"v9_pf_int8" + sp, "v9_pf on the int8 cache", true,
             [&] { attn::attn_v9<int8_t, true, false><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc, dO, dCnt); reduce2(); }},
            {"v9_fuse_int8" + sp, "v7 int8 + last block merges splits (no reduce kernel)", true,
             [&] { attn::attn_v9<int8_t, false, true><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc, dO, dCnt); }},
            {"v9_pf_fuse" + sp, "prefetch + fused merge", false,
             [&] { attn::attn_v9<half, true, true><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, dPm, dPl, dPacc, dO, dCnt); }},
            {"v9_pf_fuse_int8" + sp, "prefetch + fused merge on the int8 cache", true,
             [&] { attn::attn_v9<int8_t, true, true><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, dPm, dPl, dPacc, dO, dCnt); }},
            {"v10_tc" + sp, "Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores", false,
             [&] { attn::attn_v10<half, false><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, p, nullptr, 0, dPm, dPl, dPacc); reduce2(); }},
            {"v10_tc_int8" + sp, "v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick)", true,
             [&] { attn::attn_v10<int8_t, false><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, p, nullptr, 0, dPm, dPl, dPacc); reduce2(); }},
        };

        // error budget scales with the output size (real V can be far from unit range)
        float out_max = 1.f;
        for (float v : ref16) out_max = std::max(out_max, std::fabs(v));
        const float tol = 3e-3f * out_max;

        std::vector<float> out(s.q_elems());
        for (auto& k : kernels) {
            CUDA_CHECK(cudaMemset(dO, 0xff, s.q_elems() * sizeof(float)));  // NaN: unwritten output fails
            k.run();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(out.data(), dO, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool finite = std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
            const float err = max_abs_diff(out.data(), (k.int8 ? ref8 : ref16).data(), out.size());
            const float err16 = max_abs_diff(out.data(), ref16.data(), out.size());
            const bool ok = finite && err < tol;

            // time one launch to pick an iteration count slow kernels can afford
            CUDA_CHECK(cudaEventRecord(e0));
            k.run();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            // best of 3 rounds: the T4's clock moves under its 70 W cap, so one round is noisy
            const int iters = ms > 50 ? 3 : opt.iters, rounds = ms > 50 ? 1 : 3;
            double us = 1e30;
            for (int rd = 0; rd < rounds; ++rd) {
                CUDA_CHECK(cudaEventRecord(e0));
                for (int i = 0; i < iters; ++i) k.run();
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                us = std::min(us, ms * 1e3 / iters);
            }
            const double gbs = (k.int8 ? bytes8 : bytes16) / (us * 1e-6) / 1e9;
            rows.push_back({shape_name, k.name, k.idea, us, gbs, 100 * gbs / ceiling, err, err16, ok, k.int8});
            std::printf("  %-18s %10.1f us %6.0f GB/s %4.0f%% of ceiling  36 layers %7.2f ms  err %.1e%s %s\n",
                        k.name.c_str(), us, gbs, 100 * gbs / ceiling, LAYERS * us / 1e3, err,
                        k.int8 ? (" (vs fp16 " + std::to_string(err16).substr(0, 7) + ")").c_str() : "",
                        ok ? "ok" : "FAIL");
            fflush(stdout);
        }
        for (void* ptr : std::initializer_list<void*>{dQ, dK, dV, dKq, dVq, dKs, dVs, dO, dPm, dPl, dPacc, dCnt})
            cudaFree(ptr);
    }

    // ---------------------------------------------------------------- report
    std::string md;
    char line[512];
    std::snprintf(line, sizeof line,
                  "# Decode attention on %s\n\nQwen3-4B heads (32 query, 8 KV, dim 128). Measured "
                  "bandwidth ceiling **%.0f GB/s** (%.0f%% of the %.0f GB/s spec). `36 layers` = one "
                  "decode step's attention. `err` is against the CPU reference for the same cache "
                  "format; `vs fp16` is the int8 cache's distance from fp16 attention.\n\n",
                  prop.name, ceiling, 100 * ceiling / opt.peak_gbs, opt.peak_gbs);
    md += line;
    md += "| shape | kernel | idea | us | GB/s | % ceiling | 36 layers ms | err | vs fp16 | check |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n";
    for (const Row& r : rows) {
        std::snprintf(line, sizeof line, "| %s | %s | %s | %.1f | %.0f | %.0f | %.2f | %.1e | %s | %s |\n",
                      r.shape.c_str(), r.kernel.c_str(), r.idea.c_str(), r.us, r.gbs, r.pct,
                      LAYERS * r.us / 1e3, r.err, r.int8 ? (std::to_string(r.err_vs_fp16).substr(0, 7)).c_str() : "",
                      r.ok ? "ok" : "**FAIL**");
        md += line;
    }
    std::printf("\n%s", md.c_str());
    if (!opt.md.empty()) {
        FILE* fp = std::fopen(opt.md.c_str(), "w");
        if (!fp) { std::perror(opt.md.c_str()); return 1; }
        std::fputs(md.c_str(), fp);
        std::fclose(fp);
        std::printf("\nwrote %s\n", opt.md.c_str());
    }
    return std::all_of(rows.begin(), rows.end(), [](const Row& r) { return r.ok; }) ? 0 : 1;
}
