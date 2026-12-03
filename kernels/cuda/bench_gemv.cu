// Benchmark + verify the decode matmul kernels on Qwen3-4B's layer shapes.
//
//   nvcc -O3 -std=c++17 -arch=sm_75 -Ikernels/common kernels/cuda/bench_gemv.cu -o bench_gemv
//   ./bench_gemv                                  # all shapes, batch 1,4,8
//   ./bench_gemv --batch 1 --shapes qkv_proj,down_proj --iters 50
//   ./bench_gemv --md results/kernels-cuda-T4.md
//
// For each shape and batch size: build fp16 / w4 / w8a8 weights from the same
// random matrix, check every kernel against the CPU reference, time it with
// cold L2 (weights are rotated through enough copies to exceed the L2 cache,
// like a real decode step where each layer's weights are read once), and
// report GB/s against the measured bandwidth ceiling. Then add up a full
// Qwen3-4B decode step (36 layers + lm_head) per format: the matmul part of
// the time per token, comparable with what vLLM measured end to end.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gemv_kernels.cuh"
#include "gemv_ref.hpp"

using namespace inferlab;

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        cudaError_t e_ = (call);                                                            \
        if (e_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_),      \
                         __FILE__, __LINE__, cudaGetErrorString(e_));                       \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static int cdiv(long a, long b) { return int((a + b - 1) / b); }

// ---------------------------------------------------------------- kernels table
enum Fmt { FP16, W4, W8A8 };
static const char* FMT_NAME[] = {"fp16", "w4", "w8a8"};

struct Bufs {  // one copy of the weights + shared activations/output
    const half* w16 = nullptr;
    const uint32_t* qw = nullptr;
    const half* sc = nullptr;
    const uint8_t* zr = nullptr;
    const int8_t* w8 = nullptr;
    const float* w8s = nullptr;
    const half* x = nullptr;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    float* y = nullptr;
    int N = 0, K = 0;
};

#define DISPATCH_B(B, ...)                                                   \
    switch (B) {                                                             \
        case 1: { constexpr int BB = 1; __VA_ARGS__; } break;               \
        case 2: { constexpr int BB = 2; __VA_ARGS__; } break;               \
        case 4: { constexpr int BB = 4; __VA_ARGS__; } break;               \
        case 8: { constexpr int BB = 8; __VA_ARGS__; } break;               \
        default: std::fprintf(stderr, "batch %d not compiled\n", B); std::exit(1); \
    }

template <int R>
static int grid_rows(int N) { return cdiv(N, gemv::WARPS_PER_BLOCK * R); }

struct Kernel {
    const char* name;
    Fmt fmt;
    const char* idea;
    void (*launch)(const Bufs&, int B);
};

static const Kernel KERNELS[] = {
    {"fp16_v0_naive", FP16, "one thread per row (uncoalesced)",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::fp16_naive<BB><<<cdiv(b.N, gemv::THREADS), gemv::THREADS>>>(b.w16, b.x, b.y, b.N, b.K)); }},
    {"fp16_v1_warp", FP16, "warp per row, 16-byte coalesced loads",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::fp16_warp<BB, 1><<<grid_rows<1>(b.N), gemv::THREADS>>>(b.w16, b.x, b.y, b.N, b.K)); }},
    {"fp16_v2_rows4", FP16, "warp per 4 rows, activations reused",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::fp16_warp<BB, 4><<<grid_rows<4>(b.N), gemv::THREADS>>>(b.w16, b.x, b.y, b.N, b.K)); }},
    {"fp16_v3_mma", FP16, "tensor cores (mma m16n8k8), 4 warps split K",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::fp16_mma<BB, 2, 1><<<cdiv(b.N, 32), gemv::THREADS>>>(b.w16, b.x, b.y, b.N, b.K)); }},
    {"fp16_v4_mma_wide", FP16, "v3 with 32-byte reads per thread per row",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::fp16_mma<BB, 2, 2><<<cdiv(b.N, 32), gemv::THREADS>>>(b.w16, b.x, b.y, b.N, b.K)); }},
    {"w4_v0_simple", W4, "unpack: shift, mask, int->float per weight",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w4_gemv<BB, 1, false><<<grid_rows<1>(b.N), gemv::THREADS>>>(b.qw, b.sc, b.zr, b.x, b.y, b.N, b.K)); }},
    {"w4_v1_fast", W4, "magic-number unpack, half2 math",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w4_gemv<BB, 1, true><<<grid_rows<1>(b.N), gemv::THREADS>>>(b.qw, b.sc, b.zr, b.x, b.y, b.N, b.K)); }},
    {"w4_v2_rows4", W4, "v1 + 4 rows per warp",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w4_gemv<BB, 4, true><<<grid_rows<4>(b.N), gemv::THREADS>>>(b.qw, b.sc, b.zr, b.x, b.y, b.N, b.K)); }},
    {"w4_v3_mma", W4, "unpack in registers, tensor cores do the math",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w4_mma<BB, 2, 2><<<cdiv(b.N, 32), gemv::THREADS>>>(b.qw, b.sc, b.zr, b.x, b.y, b.N, b.K)); }},
    {"w4_v4_mma_wide", W4, "v3 with a whole 128-weight group per step",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w4_mma<BB, 2, 4><<<cdiv(b.N, 32), gemv::THREADS>>>(b.qw, b.sc, b.zr, b.x, b.y, b.N, b.K)); }},
    {"w8a8_v0_dp4a", W8A8, "int8 x int8, __dp4a",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w8a8_dp4a<BB, 1><<<grid_rows<1>(b.N), gemv::THREADS>>>(b.w8, b.w8s, b.xq, b.xs, b.y, b.N, b.K)); }},
    {"w8a8_v1_rows4", W8A8, "v0 + 4 rows per warp",
     [](const Bufs& b, int B) { DISPATCH_B(B, gemv::w8a8_dp4a<BB, 4><<<grid_rows<4>(b.N), gemv::THREADS>>>(b.w8, b.w8s, b.xq, b.xs, b.y, b.N, b.K)); }},
};

static const float TOL[] = {2e-3f, 1e-2f, 1e-4f};  // fp16, w4 (half2 math), w8a8 (exact ints)

// ---------------------------------------------------------------- options
struct Opts {
    std::vector<int> batches{1, 4, 8};
    std::vector<std::string> shapes;  // empty = all
    int iters = 20;
    double peak_gbs = 320;  // T4 spec
    std::string md;
};

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--batch") { o.batches.clear(); for (auto& s : split(next())) o.batches.push_back(std::atoi(s.c_str())); }
        else if (a == "--shapes") o.shapes = split(next());
        else if (a == "--iters") o.iters = std::atoi(next().c_str());
        else if (a == "--peak-gbs") o.peak_gbs = std::atof(next().c_str());
        else if (a == "--md") o.md = next();
        else { std::fprintf(stderr, "unknown flag %s\n", a.c_str()); std::exit(2); }
    }
    for (int b : o.batches)
        if (b != 1 && b != 2 && b != 4 && b != 8) { std::fprintf(stderr, "--batch values: 1,2,4,8\n"); std::exit(2); }
    return o;
}

// ---------------------------------------------------------------- helpers
template <typename T>
static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct Rng {  // fast uniform in [-a, a]; the lm_head matrix has 389M weights
    uint64_t s;
    float next(float a) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return a * (float(uint32_t(s >> 40)) / float(1u << 24) * 2.f - 1.f);
    }
};

// Rows checked against the CPU reference: all of them for small matrices,
// an even sample (plus the last row) for big ones.
static std::vector<int> rows_to_check(int N) {
    std::vector<int> rows;
    int step = N <= 8192 ? 1 : N / 4096;
    for (int n = 0; n < N; n += step) rows.push_back(n);
    if (rows.back() != N - 1) rows.push_back(N - 1);
    return rows;
}

static double measure_ceiling(size_t bytes) {
    size_t n = bytes / sizeof(uint4);
    uint4* buf;
    uint32_t* out;
    CUDA_CHECK(cudaMalloc(&buf, n * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&out, 4));
    CUDA_CHECK(cudaMemset(buf, 1, n * sizeof(uint4)));
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    double best = 0;
    for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaEventRecord(a));
        gemv::bw_read<<<sms * 8, 256>>>(buf, n, out);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (rep) best = std::max(best, bytes / (ms * 1e-3) / 1e9);  // rep 0 = warm-up
    }
    CUDA_CHECK(cudaGetLastError());
    cudaFree(buf);
    cudaFree(out);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

struct Row {
    std::string shape, kernel, idea;
    Fmt fmt;
    int B, N, K;
    double us, bytes, gbs, pct_ceiling, err;
    bool ok;
};

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    Opts opt = parse(argc, argv);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const size_t l2 = size_t(prop.l2CacheSize);
    std::printf("device %s, sm_%d%d, %d SMs, L2 %.1f MB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, l2 / 1e6);
    const double ceiling = measure_ceiling(size_t(256) << 20);
    std::printf("bandwidth ceiling (256 MB streaming read): %.0f GB/s = %.0f%% of %.0f GB/s spec\n\n",
                ceiling, 100 * ceiling / opt.peak_gbs, opt.peak_gbs);

    const int maxB = *std::max_element(opt.batches.begin(), opt.batches.end());
    std::vector<Row> rows;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const GemvShape& s : qwen3_4b_shapes()) {
        if (!opt.shapes.empty() && std::find(opt.shapes.begin(), opt.shapes.end(), s.name) == opt.shapes.end())
            continue;
        const int N = s.N, K = s.K;
        std::printf("== %s  N=%d K=%d: building weights...\n", s.name, N, K);
        fflush(stdout);

        // same matrix in all three formats
        Rng rng{0x1234567ull + uint64_t(N) * 31 + K};
        std::vector<float> Wf(size_t(N) * K);
        for (auto& w : Wf) w = rng.next(0.035f);  // ~ N(0, 0.02)-sized weights
        std::vector<uint16_t> W16(Wf.size());
        for (size_t i = 0; i < Wf.size(); ++i) W16[i] = float_to_half(Wf[i]);
        W4Matrix m4 = quantize_w4(Wf.data(), N, K);
        W8Matrix m8 = quantize_w8(Wf.data(), N, K);
        Wf.clear();
        Wf.shrink_to_fit();

        // activations for the largest batch; smaller batches use the first B rows
        std::vector<float> xf(size_t(maxB) * K);
        for (auto& v : xf) v = round_half(rng.next(1.7f));
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = float_to_half(xf[i]);

        const size_t bytes16 = W16.size() * 2, bytes4 = m4.bytes(), bytes8 = m8.bytes();
        // enough weight copies that cycling through them never hits in L2
        auto copies_for = [&](size_t bytes) -> size_t {
            return bytes >= 2 * l2 ? 1 : (2 * l2 + bytes - 1) / bytes + 1;  // big ones evict themselves
        };
        const size_t c16 = copies_for(bytes16), c4 = copies_for(bytes4), c8 = copies_for(bytes8);
        const size_t ncopies = std::max({c16, c4, c8});

        std::vector<Bufs> bufs(ncopies);
        std::vector<void*> to_free;
        half* d_x = reinterpret_cast<half*>(upload(xh));
        float* d_y;
        CUDA_CHECK(cudaMalloc(&d_y, size_t(maxB) * N * sizeof(float)));
        int8_t* d_xq;
        float* d_xs;
        CUDA_CHECK(cudaMalloc(&d_xq, size_t(maxB) * K));
        CUDA_CHECK(cudaMalloc(&d_xs, maxB * sizeof(float)));
        to_free.insert(to_free.end(), {d_x, d_y, d_xq, d_xs});
        for (size_t c = 0; c < ncopies; ++c) {
            Bufs& b = bufs[c];
            b.N = N;
            b.K = K;
            b.x = d_x;
            b.y = d_y;
            b.xq = d_xq;
            b.xs = d_xs;
            // copies beyond what a format needs point back at its first copy
            if (c < c16) { b.w16 = reinterpret_cast<half*>(upload(W16)); to_free.push_back((void*)b.w16); }
            else b.w16 = bufs[c % c16].w16;
            if (c < c4) {
                b.qw = upload(m4.qweight); b.sc = reinterpret_cast<half*>(upload(m4.scales)); b.zr = upload(m4.zeros);
                to_free.insert(to_free.end(), {(void*)b.qw, (void*)b.sc, (void*)b.zr});
            } else { b.qw = bufs[c % c4].qw; b.sc = bufs[c % c4].sc; b.zr = bufs[c % c4].zr; }
            if (c < c8) {
                b.w8 = upload(m8.qweight); b.w8s = upload(m8.scales);
                to_free.insert(to_free.end(), {(void*)b.w8, (void*)b.w8s});
            } else { b.w8 = bufs[c % c8].w8; b.w8s = bufs[c % c8].w8s; }
        }

        const std::vector<int> check_rows = rows_to_check(N);
        for (int B : opt.batches) {
            // int8 activations: quantized on the CPU so the matmul is checked on exact inputs;
            // the GPU quantize kernel is checked and timed on its own below
            std::vector<int8_t> xq(size_t(B) * K);
            std::vector<float> xs(B);
            quantize_act8(xf.data(), B, K, xq.data(), xs.data());
            CUDA_CHECK(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xs, xs.data(), B * sizeof(float), cudaMemcpyHostToDevice));

            // CPU reference on the checked rows, per format
            std::map<int, std::vector<float>> ref;  // fmt -> [B][rows]
            for (int f : {FP16, W4, W8A8}) ref[f].assign(size_t(B) * check_rows.size(), 0.f);
            std::vector<float> row4(K);
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const int n = check_rows[ri];
                for (int k = 0; k < K; ++k) row4[k] = w4_dequant(m4, n, k);
                for (int b = 0; b < B; ++b) {
                    double a16 = 0, a4 = 0;
                    int32_t a8 = 0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = xf[size_t(b) * K + k];
                        a16 += double(half_to_float(W16[size_t(n) * K + k])) * xv;
                        a4 += double(row4[k]) * xv;
                        a8 += int32_t(m8.qweight[size_t(n) * K + k]) * xq[size_t(b) * K + k];
                    }
                    ref[FP16][b * check_rows.size() + ri] = float(a16);
                    ref[W4][b * check_rows.size() + ri] = float(a4);
                    ref[W8A8][b * check_rows.size() + ri] = float(a8) * m8.scales[n] * xs[b];
                }
            }

            std::vector<float> y(size_t(B) * N), got(size_t(B) * check_rows.size());
            for (const Kernel& kern : KERNELS) {
                // correctness
                CUDA_CHECK(cudaMemset(d_y, 0xff, size_t(B) * N * sizeof(float)));  // NaN: unwritten rows fail
                kern.launch(bufs[0], B);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int b = 0; b < B; ++b)
                    for (size_t ri = 0; ri < check_rows.size(); ++ri)
                        got[b * check_rows.size() + ri] = y[size_t(b) * N + check_rows[ri]];
                float err = max_rel_err(got.data(), ref[kern.fmt].data(), got.size());
                bool ok = std::isfinite(err) && err <= TOL[kern.fmt];
                for (float v : got) ok &= std::isfinite(v);

                // timing: cycle weight copies so every launch reads from DRAM
                const size_t nc = kern.fmt == FP16 ? c16 : kern.fmt == W4 ? c4 : c8;
                for (int w = 0; w < 3; ++w) kern.launch(bufs[w % nc], B);
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int it = 0; it < opt.iters; ++it) kern.launch(bufs[it % nc], B);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaGetLastError());
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us = ms * 1e3 / opt.iters;
                const size_t wbytes = kern.fmt == FP16 ? bytes16 : kern.fmt == W4 ? bytes4 : bytes8;
                const size_t xbytes = size_t(B) * K * (kern.fmt == W8A8 ? 1 : 2);
                const double bytes = double(wbytes + xbytes + size_t(B) * N * 4);
                const double gbs = bytes / (us * 1e-6) / 1e9;
                rows.push_back({s.name, kern.name, kern.idea, kern.fmt, B, N, K, us, bytes, gbs,
                                100 * gbs / ceiling, err, ok});
                std::printf("  B=%d %-15s %9.1f us %7.0f GB/s %5.0f%% of ceiling  err %.1e %s\n", B,
                            kern.name, us, gbs, 100 * gbs / ceiling, err, ok ? "ok" : "FAIL");
                fflush(stdout);
            }

            {  // activation quantization kernel: matches the CPU rule, and its cost
                gemv::quantize_act8<<<B, 256>>>(d_x, K, d_xq, d_xs);
                CUDA_CHECK(cudaGetLastError());
                std::vector<int8_t> gq(size_t(B) * K);
                CUDA_CHECK(cudaMemcpy(gq.data(), d_xq, gq.size(), cudaMemcpyDeviceToHost));
                size_t off = 0;  // exact ties may round differently (half-even vs half-away): off by 1 is fine
                for (size_t i = 0; i < gq.size(); ++i) off += std::abs(int(gq[i]) - int(xq[i])) > 1;
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int it = 0; it < opt.iters; ++it) gemv::quantize_act8<<<B, 256>>>(d_x, K, d_xq, d_xs);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                std::printf("  B=%d %-15s %9.1f us (int8 activations, off by >1: %zu)\n", B, "quantize_act8",
                            ms * 1e3 / opt.iters, off);
                // restore the CPU-quantized activations for the next batch's correctness runs
                CUDA_CHECK(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
            }
        }
        for (void* p : to_free) cudaFree(p);
    }

    // ---------------------------------------------------------------- report
    std::string md;
    char line[512];
    auto add = [&](const char* fmt, auto... a) { std::snprintf(line, sizeof line, fmt, a...); md += line; };
    add("# Decode matmul kernels on %s\n\n", prop.name);
    add("Measured bandwidth ceiling: **%.0f GB/s** (%.0f%% of the %.0f GB/s spec). "
        "Weights are cold in L2 on every launch. `%% ceiling` = achieved / measured ceiling.\n\n",
        ceiling, 100 * ceiling / opt.peak_gbs, opt.peak_gbs);
    md += "| kernel | idea |\n|---|---|\n";
    for (const Kernel& k : KERNELS) add("| %s | %s |\n", k.name, k.idea);
    md += "\n| shape | B | kernel | us | GB/s | % ceiling | max rel err | check |\n|---|---|---|---|---|---|---|---|\n";
    for (const Row& r : rows)
        add("| %s | %d | %s | %.1f | %.0f | %.0f | %.1e | %s |\n", r.shape.c_str(), r.B, r.kernel.c_str(),
            r.us, r.gbs, r.pct_ceiling, r.err, r.ok ? "ok" : "**FAIL**");

    // whole decode step: best passing kernel per (format, shape, B); lm_head stays fp16
    // in every format (as in vLLM's AWQ models)
    add("\n## One Qwen3-4B decode step, matmuls only\n\n"
        "36 x (qkv + o + gate_up + down) + lm_head (fp16 in every format). "
        "Floor = bytes / measured ceiling. vLLM measured 37.4 ms (fp16) and 15.9 ms (AWQ) per "
        "token end to end at B=1; the gap to these numbers is attention, norms, sampling "
        "and scheduling.\n\n| format | B | matmul ms/step | floor ms | %% of floor |\n|---|---|---|---|---|\n");
    for (int B : opt.batches)
        for (int f : {FP16, W4, W8A8}) {
            double total = 0, floor_ms = 0;
            bool complete = true;
            for (const GemvShape& s : qwen3_4b_shapes()) {
                const bool head = std::string(s.name) == "lm_head";
                const int use = head ? FP16 : f;
                const Row* best = nullptr;
                for (const Row& r : rows)
                    if (r.shape == s.name && r.B == B && r.fmt == use && r.ok && (!best || r.us < best->us))
                        best = &r;
                if (!best) { complete = false; break; }
                const double mult = head ? 1 : QWEN3_4B_LAYERS;
                total += mult * best->us / 1e3;
                floor_ms += mult * best->bytes / (ceiling * 1e9) * 1e3;
            }
            if (complete)
                add("| %s | %d | %.2f | %.2f | %.0f%% |\n", FMT_NAME[f], B, total, floor_ms,
                    100 * floor_ms / total);
            else
                add("| %s | %d | (needs all five shapes) | | |\n", FMT_NAME[f], B);
        }

    std::printf("\n%s", md.c_str());
    if (!opt.md.empty()) {
        FILE* fp = std::fopen(opt.md.c_str(), "w");
        if (!fp) { std::perror(opt.md.c_str()); return 1; }
        std::fputs(md.c_str(), fp);
        std::fclose(fp);
        std::printf("\nwrote %s\n", opt.md.c_str());
    }
    bool all_ok = std::all_of(rows.begin(), rows.end(), [](const Row& r) { return r.ok; });
    return all_ok ? 0 : 1;
}
