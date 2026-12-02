// Checks the matvec references and the bit tricks the CUDA kernels rely on.
// Runs on any CPU (no CUDA), so CI and a Mac can check them.
#include <cstdio>
#include <random>

#include "gemv_ref.hpp"

using namespace inferlab;

static int failures = 0;

static void check(const char* name, bool ok, double detail = 0) {
    std::printf("%-58s %s (%.3g)\n", name, ok ? "PASS" : "FAIL", detail);
    if (!ok) ++failures;
}

static std::vector<float> random_vec(size_t n, float sd, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

int main() {
    {  // half conversion: exact for representable values, round-trip for all 65536 bit patterns
        bool ok = true;
        for (uint32_t h = 0; h < 0x10000; ++h) {
            uint16_t b = uint16_t(h);
            if (((b >> 10) & 0x1f) == 31 && (b & 0x3ff)) continue;  // NaN payloads
            ok &= float_to_half(half_to_float(b)) == b;
        }
        check("half <-> float round-trips every finite half", ok);
        check("float_to_half rounds 1 + 2^-11 to even (1.0)", float_to_half(1.f + 1.f / 2048) == 0x3c00);
        check("float_to_half overflows to inf", float_to_half(1e6f) == 0x7c00);
    }
    {  // the fp16 "magic number" dequant used by gemv_w4_fast:
       // OR a 4-bit q into the low mantissa bits of 1024.0 (0x6400) gives 1024 + q exactly
        bool ok = true;
        for (uint32_t q = 0; q < 16; ++q) ok &= half_to_float(uint16_t(0x6400 | q)) == 1024.f + q;
        check("half(0x6400 | q) == 1024 + q for q in 0..15", ok);
    }
    {  // W4_ORDER: shifting a word by 4p and masking 0x000F000F yields weights (2p, 2p+1)
        uint32_t word = 0;
        for (int pos = 0; pos < 8; ++pos) word |= uint32_t(W4_ORDER[pos]) << (4 * pos);  // q = k
        bool ok = true;
        for (int p = 0; p < 4; ++p) {
            uint32_t pair = (word >> (4 * p)) & 0x000F000Fu;
            ok &= (pair & 0xf) == uint32_t(2 * p) && (pair >> 16) == uint32_t(2 * p + 1);
        }
        check("interleaved nibbles give consecutive weight pairs", ok);
    }
    {  // w4 quantization: values come back within half a step of the group's scale
        int N = 8, K = 512;
        auto W = random_vec(size_t(N) * K, 0.02f, 1);
        W4Matrix m = quantize_w4(W.data(), N, K);
        double worst = 0;
        bool ok = true;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                size_t g = size_t(n) * (K / W4_GROUP) + k / W4_GROUP;
                double step = half_to_float(m.scales[g]);
                double err = std::fabs(w4_dequant(m, n, k) - W[size_t(n) * K + k]);
                worst = std::fmax(worst, err / step);
                ok &= err <= 0.51 * step + 1e-7;
            }
        check("w4 dequant error <= half a quantization step", ok, worst);
        check("w4 bytes = K/2 + 3/128 per row of K", m.bytes() == size_t(N) * (K / 2 + 3 * K / 128));
    }
    {  // references agree on a small problem
        int B = 3, N = 64, K = 1024;
        auto W = random_vec(size_t(N) * K, 0.02f, 2);
        auto x = random_vec(size_t(B) * K, 1.f, 3);
        for (auto& v : x) v = round_half(v);
        std::vector<uint16_t> Wh(W.size());
        for (size_t i = 0; i < W.size(); ++i) Wh[i] = float_to_half(W[i]);
        std::vector<float> y16(size_t(B) * N), y4(size_t(B) * N), y8(size_t(B) * N);
        gemv_fp16_ref(Wh.data(), x.data(), B, N, K, y16.data());

        W4Matrix m4 = quantize_w4(W.data(), N, K);
        gemv_w4_ref(m4, x.data(), B, y4.data());
        float e4 = max_rel_err(y4.data(), y16.data(), y16.size());
        check("w4 result within 15% of fp16 (random weights: ~12% expected)", e4 < 0.15f, e4);

        W8Matrix m8 = quantize_w8(W.data(), N, K);
        std::vector<int8_t> xq(x.size());
        std::vector<float> xs(B);
        quantize_act8(x.data(), B, K, xq.data(), xs.data());
        gemv_w8a8_ref(m8, xq.data(), xs.data(), B, y8.data());
        float e8 = max_rel_err(y8.data(), y16.data(), y16.size());
        check("w8a8 result within 3% of fp16 (quantization error)", e8 < 0.03f, e8);
        check("w8a8 is closer to fp16 than w4", e8 < e4, e8 / e4);
    }
    {  // shapes: every K must suit the kernels (multiple of the 128 group and of 256 for fp16 loads)
        bool ok = true;
        for (auto& s : qwen3_4b_shapes()) ok &= s.K % 256 == 0 && s.K % W4_GROUP == 0;
        check("Qwen3-4B shapes are multiples of 256 along K", ok);
    }
    std::printf("\n%s\n", failures ? "SOME TESTS FAILED" : "all gemv reference tests passed");
    return failures ? 1 : 0;
}
