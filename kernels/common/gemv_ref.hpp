// CPU reference for the decode matmul: y[b][n] = sum_k W[n][k] * x[b][k].
//
// During decode each linear layer multiplies its weight matrix W (N outputs x K
// inputs) by a handful of activation vectors x (B = tokens in the batch). Every
// weight is read once per step and used for only B multiply-adds, so the step
// costs (weight bytes / bandwidth) unless the arithmetic per weight gets too
// expensive. This header defines the three weight formats the CUDA kernels use
// and computes the exact answers they are checked against. No CUDA here, so it
// builds and is tested on any machine.
//
//   fp16   W as IEEE half                           2 bytes per weight
//   w4     AWQ-style 4-bit: q in 0..15 per weight,  0.5 bytes per weight
//          per (row, 128-wide group) a half scale s and a 4-bit zero z;
//          w = (q - z) * s.  Activations stay fp16 ("W4A16").
//   w8a8   int8 weights with a float scale per row, int8 activations with a
//          float scale per token; integer dot products ("W8A8", T4 has int8
//          tensor cores at 2x the fp16 rate).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace inferlab {

// ---------------------------------------------------------------- half <-> float
inline float half_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalize
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t float_to_half(float f) {  // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (man ? 0x200u : 0));
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        man |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp), half_man = man >> shift, rem = man & ((1u << shift) - 1),
                 mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half_man & 1))) ++half_man;
        return uint16_t(sign | half_man);
    }
    uint32_t half_man = man >> 13, rem = man & 0x1fffu;
    uint32_t h = sign | (uint32_t(exp) << 10) | half_man;
    if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1))) ++h;  // may carry into exp: correct
    return uint16_t(h);
}

inline float round_half(float f) { return half_to_float(float_to_half(f)); }

// ---------------------------------------------------------------- shapes
struct GemvShape {
    const char* name;
    int N;  // output features (rows of W)
    int K;  // input features (columns of W)
};

// Qwen3-4B decode, per layer (36 layers) + the output head. Fused like vLLM:
// q,k,v share one matmul (4096 + 1024 + 1024 rows), gate and up share one.
inline std::vector<GemvShape> qwen3_4b_shapes() {
    return {{"qkv_proj", 6144, 2560},
            {"o_proj", 2560, 4096},
            {"gate_up_proj", 19456, 2560},
            {"down_proj", 2560, 9728},
            {"lm_head", 151936, 2560}};
}
constexpr int QWEN3_4B_LAYERS = 36;

// ---------------------------------------------------------------- w4 format
constexpr int W4_GROUP = 128;  // weights per (scale, zero) pair along K

// Nibble order inside each 32-bit word. Word j of a row holds k = 8j .. 8j+7,
// but not in order: position p (bits 4p..4p+3) holds k = 8j + W4_ORDER[p].
// Why: masking a word with 0x000F000F after shifting by 4p picks nibbles p and
// p+4, i.e. bits 0-3 and 16-19, exactly the two fp16 halves of a half2. With
// this order those two are consecutive weights (2i, 2i+1), so they line up
// with a plain half2 of activations: no shuffling at run time.
constexpr int W4_ORDER[8] = {0, 2, 4, 6, 1, 3, 5, 7};

struct W4Matrix {
    int N = 0, K = 0;
    std::vector<uint32_t> qweight;  // [N][K/8]
    std::vector<uint16_t> scales;   // [N][K/128] half bits
    std::vector<uint8_t> zeros;     // [N][K/128] 0..15
    size_t bytes() const {
        return qweight.size() * 4 + scales.size() * 2 + zeros.size();
    }
};

inline int w4_get(const W4Matrix& m, int n, int k) {
    uint32_t word = m.qweight[size_t(n) * (m.K / 8) + k / 8];
    for (int p = 0; p < 8; ++p)
        if (W4_ORDER[p] == k % 8) return int((word >> (4 * p)) & 0xf);
    return -1;
}

inline float w4_dequant(const W4Matrix& m, int n, int k) {
    size_t g = size_t(n) * (m.K / W4_GROUP) + k / W4_GROUP;
    return float(w4_get(m, n, k) - m.zeros[g]) * half_to_float(m.scales[g]);
}

// Asymmetric min/max quantization per group (what AWQ stores; AWQ also rescales
// channels before this step to protect important weights, which changes the
// numbers but not the format or the kernel).
inline W4Matrix quantize_w4(const float* W, int N, int K) {
    W4Matrix m;
    m.N = N;
    m.K = K;
    m.qweight.assign(size_t(N) * K / 8, 0);
    m.scales.resize(size_t(N) * K / W4_GROUP);
    m.zeros.resize(size_t(N) * K / W4_GROUP);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < K / W4_GROUP; ++g) {
            const float* w = W + size_t(n) * K + g * W4_GROUP;
            float lo = w[0], hi = w[0];
            for (int i = 1; i < W4_GROUP; ++i) { lo = std::fmin(lo, w[i]); hi = std::fmax(hi, w[i]); }
            float s = round_half(std::fmax((hi - lo) / 15.f, 1e-8f));
            int z = int(std::lround(-lo / s));
            z = z < 0 ? 0 : z > 15 ? 15 : z;
            size_t gi = size_t(n) * (K / W4_GROUP) + g;
            m.scales[gi] = float_to_half(s);
            m.zeros[gi] = uint8_t(z);
            for (int i = 0; i < W4_GROUP; ++i) {
                int k = g * W4_GROUP + i;
                int q = int(std::lround(w[i] / s)) + z;
                q = q < 0 ? 0 : q > 15 ? 15 : q;
                int pos = 0;
                while (W4_ORDER[pos] != k % 8) ++pos;
                m.qweight[size_t(n) * (K / 8) + k / 8] |= uint32_t(q) << (4 * pos);
            }
        }
    }
    return m;
}

// ---------------------------------------------------------------- w8a8 format
struct W8Matrix {
    int N = 0, K = 0;
    std::vector<int8_t> qweight;  // [N][K]
    std::vector<float> scales;    // [N]
    size_t bytes() const { return qweight.size() + scales.size() * 4; }
};

inline W8Matrix quantize_w8(const float* W, int N, int K) {  // symmetric, per row
    W8Matrix m;
    m.N = N;
    m.K = K;
    m.qweight.resize(size_t(N) * K);
    m.scales.resize(N);
    for (int n = 0; n < N; ++n) {
        float amax = 0;
        for (int k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(W[size_t(n) * K + k]));
        float s = amax > 0 ? amax / 127.f : 1.f;
        m.scales[n] = s;
        for (int k = 0; k < K; ++k) {
            long q = std::lround(W[size_t(n) * K + k] / s);
            m.qweight[size_t(n) * K + k] = int8_t(q < -127 ? -127 : q > 127 ? 127 : q);
        }
    }
    return m;
}

// Activations: symmetric per token. Same rule the GPU's quantize kernel uses.
inline void quantize_act8(const float* x, int B, int K, int8_t* q, float* scales) {
    for (int b = 0; b < B; ++b) {
        float amax = 0;
        for (int k = 0; k < K; ++k) amax = std::fmax(amax, std::fabs(x[size_t(b) * K + k]));
        float s = amax > 0 ? amax / 127.f : 1.f;
        scales[b] = s;
        for (int k = 0; k < K; ++k) {
            long v = std::lround(x[size_t(b) * K + k] / s);
            q[size_t(b) * K + k] = int8_t(v < -127 ? -127 : v > 127 ? 127 : v);
        }
    }
}

// ---------------------------------------------------------------- references
// x is [B][K] (already rounded to half where the kernel reads half), y is [B][N].
inline void gemv_fp16_ref(const uint16_t* W, const float* x, int B, int N, int K, float* y) {
    for (int b = 0; b < B; ++b)
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            const uint16_t* w = W + size_t(n) * K;
            for (int k = 0; k < K; ++k) acc += double(half_to_float(w[k])) * x[size_t(b) * K + k];
            y[size_t(b) * N + n] = float(acc);
        }
}

inline void gemv_w4_ref(const W4Matrix& m, const float* x, int B, float* y) {
    std::vector<float> row(m.K);
    for (int n = 0; n < m.N; ++n) {
        for (int k = 0; k < m.K; ++k) row[k] = w4_dequant(m, n, k);
        for (int b = 0; b < B; ++b) {
            double acc = 0;
            for (int k = 0; k < m.K; ++k) acc += double(row[k]) * x[size_t(b) * m.K + k];
            y[size_t(b) * m.N + n] = float(acc);
        }
    }
}

// Exact integer math, then the two scales: the GPU result should match closely.
inline void gemv_w8a8_ref(const W8Matrix& m, const int8_t* xq, const float* xs, int B, float* y) {
    for (int b = 0; b < B; ++b)
        for (int n = 0; n < m.N; ++n) {
            int32_t acc = 0;
            const int8_t* w = m.qweight.data() + size_t(n) * m.K;
            for (int k = 0; k < m.K; ++k) acc += int32_t(w[k]) * xq[size_t(b) * m.K + k];
            y[size_t(b) * m.N + n] = float(acc) * m.scales[n] * xs[b];
        }
}

// Error of `got` against `want`, relative to the largest |want| (outputs near 0
// make per-element relative error meaningless).
inline float max_rel_err(const float* got, const float* want, size_t n) {
    float worst = 0, scale = 1e-6f;
    for (size_t i = 0; i < n; ++i) scale = std::fmax(scale, std::fabs(want[i]));
    for (size_t i = 0; i < n; ++i) worst = std::fmax(worst, std::fabs(got[i] - want[i]));
    return worst / scale;
}

}  // namespace inferlab
