// CPU reference for decode attention: one new query token per sequence
// attends to that sequence's whole KV cache. Shared by every backend's tests.
//
// Layouts (row-major, contiguous):
//   Q   [B][Hq][D]        the new token's query, one vector per query head
//   K,V [B][Hkv][L][D]    KV cache; query head h reads KV head h / (Hq / Hkv)  (GQA)
//   O   [B][Hq][D]
//
// out[b,h] = sum_t softmax_t(scale * q.k_t) * v_t
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace inferlab {

struct Shape {
    int B, Hq, Hkv, L, D;
    int group() const { return Hq / Hkv; }
    size_t q_elems() const { return size_t(B) * Hq * D; }
    size_t kv_elems() const { return size_t(B) * Hkv * L * D; }
    float scale() const { return 1.0f / std::sqrt(float(D)); }
    // Bytes a perfect kernel must move: read Q, K, V once, write O once.
    size_t ideal_bytes(size_t elem_bytes) const {
        return elem_bytes * (2 * q_elems() + 2 * kv_elems());
    }
};

// Textbook two-pass softmax: scores, max, exp-sum, weighted sum of V.
template <class T>
void decode_attention_ref(const Shape& s, const T* Q, const T* K, const T* V, float* O) {
    std::vector<float> score(s.L);
    for (int b = 0; b < s.B; ++b)
        for (int h = 0; h < s.Hq; ++h) {
            const int kvh = h / s.group();
            const T* q = Q + (size_t(b) * s.Hq + h) * s.D;
            const T* k = K + (size_t(b) * s.Hkv + kvh) * s.L * s.D;
            const T* v = V + (size_t(b) * s.Hkv + kvh) * s.L * s.D;
            float mx = -INFINITY;
            for (int t = 0; t < s.L; ++t) {
                float dot = 0;
                for (int d = 0; d < s.D; ++d) dot += float(q[d]) * float(k[size_t(t) * s.D + d]);
                score[t] = dot * s.scale();
                mx = std::max(mx, score[t]);
            }
            float sum = 0;
            for (int t = 0; t < s.L; ++t) sum += (score[t] = std::exp(score[t] - mx));
            float* o = O + (size_t(b) * s.Hq + h) * s.D;
            for (int d = 0; d < s.D; ++d) {
                float acc = 0;
                for (int t = 0; t < s.L; ++t) acc += score[t] * float(v[size_t(t) * s.D + d]);
                o[d] = acc / sum;
            }
        }
}

// Single-pass "online softmax" (the trick FlashAttention / flash-decoding use):
// keep a running max m and running sum l; when m grows, rescale what you have.
// Reads each K/V row exactly once, which is what the GPU kernels do.
template <class T>
void decode_attention_online(const Shape& s, const T* Q, const T* K, const T* V, float* O) {
    std::vector<float> acc(s.D);
    for (int b = 0; b < s.B; ++b)
        for (int h = 0; h < s.Hq; ++h) {
            const int kvh = h / s.group();
            const T* q = Q + (size_t(b) * s.Hq + h) * s.D;
            const T* k = K + (size_t(b) * s.Hkv + kvh) * s.L * s.D;
            const T* v = V + (size_t(b) * s.Hkv + kvh) * s.L * s.D;
            float m = -INFINITY, l = 0;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int t = 0; t < s.L; ++t) {
                float dot = 0;
                for (int d = 0; d < s.D; ++d) dot += float(q[d]) * float(k[size_t(t) * s.D + d]);
                const float sc = dot * s.scale();
                const float m_new = std::max(m, sc);
                const float c = std::exp(m - m_new);  // rescale old state
                const float e = std::exp(sc - m_new);
                l = l * c + e;
                for (int d = 0; d < s.D; ++d) acc[d] = acc[d] * c + e * float(v[size_t(t) * s.D + d]);
                m = m_new;
            }
            float* o = O + (size_t(b) * s.Hq + h) * s.D;
            for (int d = 0; d < s.D; ++d) o[d] = acc[d] / l;
        }
}

// int8 KV cache: each row (one token of one KV head, D values) is stored as D
// int8 values in -127..127 plus one float scale = max|x| / 127, so x ~ q * scale.
// D + 4 bytes per row instead of 2D for fp16 (1.94x fewer at D = 128).
inline void quantize_kv8(const float* X, size_t rows, int D, int8_t* q, float* scales) {
    for (size_t r = 0; r < rows; ++r) {
        const float* x = X + r * D;
        float amax = 0;
        for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(x[d]));
        const float s = amax > 0 ? amax / 127.f : 1.f;
        scales[r] = s;
        for (int d = 0; d < D; ++d) {
            long v = std::lround(x[d] / s);
            q[r * D + d] = int8_t(v < -127 ? -127 : v > 127 ? 127 : v);
        }
    }
}

inline void dequantize_kv8(const int8_t* q, const float* scales, size_t rows, int D, float* X) {
    for (size_t r = 0; r < rows; ++r)
        for (int d = 0; d < D; ++d) X[r * D + d] = float(q[r * D + d]) * scales[r];
}

inline float max_abs_diff(const float* a, const float* b, size_t n) {
    float worst = 0;
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

}  // namespace inferlab
