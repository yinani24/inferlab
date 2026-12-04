// CPU reference for Quest-style sparse decode attention (v11), shared by the
// CUDA bench and the C++ tests.
//
// The KV cache of each (seq, KV head) is cut into pages of P tokens. Each page
// keeps, per dimension, the min and max of its keys. For a query q,
//     bound(page) = sum_d max(q_d * min_d, q_d * max_d)
// is at least q.k for every key k in the page (each term is the largest
// q_d * k_d can be). A page whose bound is low holds only low scores, so its
// softmax weight is small and the decode step can skip reading it.
//
// GQA: the 4 query heads of a KV head read the same pages, so one page set is
// chosen per KV head. How the heads' bounds combine into one ranking, and which
// pages are always kept, is the selection policy (QuestPolicy below).
//
// Summaries are stored as fp16 rounded *outward* (min down, max up) so the
// bound stays a true upper bound after rounding.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "attention_ref.hpp"
#include "gemv_ref.hpp"  // float_to_half / half_to_float

namespace inferlab {

// Next fp16 value toward +inf (up) or -inf (down). Finite inputs only.
inline uint16_t half_step(uint16_t h, bool up) {
    if ((h & 0x7fff) == 0) return up ? 0x0001 : 0x8001;  // +-0 -> smallest subnormal
    const bool neg = h & 0x8000;
    return (up != neg) ? uint16_t(h + 1) : uint16_t(h - 1);
}
inline uint16_t half_down(float x) {
    uint16_t h = float_to_half(x);
    return half_to_float(h) > x ? half_step(h, false) : h;
}
inline uint16_t half_up(float x) {
    uint16_t h = float_to_half(x);
    return half_to_float(h) < x ? half_step(h, true) : h;
}

inline int num_pages(int L, int page) { return (L + page - 1) / page; }

// K [B][Hkv][L][D] -> Kmin, Kmax [B][Hkv][pages][D] (fp16 bits, rounded outward).
template <class T>
void page_summaries(const Shape& s, const T* K, int page, std::vector<uint16_t>& kmin,
                    std::vector<uint16_t>& kmax) {
    const int P = num_pages(s.L, page);
    const size_t pairs = size_t(s.B) * s.Hkv;
    kmin.assign(pairs * P * s.D, 0);
    kmax.assign(pairs * P * s.D, 0);
    for (size_t pr = 0; pr < pairs; ++pr)
        for (int pg = 0; pg < P; ++pg)
            for (int d = 0; d < s.D; ++d) {
                float lo = INFINITY, hi = -INFINITY;
                for (int t = pg * page; t < std::min(s.L, (pg + 1) * page); ++t) {
                    const float k = float(K[(pr * s.L + t) * s.D + d]);
                    lo = std::min(lo, k);
                    hi = std::max(hi, k);
                }
                kmin[(pr * P + pg) * s.D + d] = half_down(lo);
                kmax[(pr * P + pg) * s.D + d] = half_up(hi);
            }
}

// Per query head: bounds [B*Hkv][G][pages] of sum_d max(q*min, q*max).
// (Unscaled q.k: only rankings and differences matter.)
template <class TQ>
std::vector<float> page_bounds_per_head(const Shape& s, const TQ* Q, const std::vector<uint16_t>& kmin,
                                        const std::vector<uint16_t>& kmax, int page) {
    const int P = num_pages(s.L, page), G = s.group();
    std::vector<float> out(size_t(s.B) * s.Hkv * G * P);
    for (int b = 0; b < s.B; ++b)
        for (int kvh = 0; kvh < s.Hkv; ++kvh)
            for (int g = 0; g < G; ++g) {
                const size_t pr = size_t(b) * s.Hkv + kvh;
                const TQ* q = Q + (size_t(b) * s.Hq + kvh * G + g) * s.D;
                for (int pg = 0; pg < P; ++pg) {
                    const size_t base = (pr * P + pg) * s.D;
                    float sum = 0;
                    for (int d = 0; d < s.D; ++d) {
                        const float qd = float(q[d]);
                        sum += std::max(qd * half_to_float(kmin[base + d]), qd * half_to_float(kmax[base + d]));
                    }
                    out[(pr * G + g) * P + pg] = sum;
                }
            }
    return out;
}

// Which pages a (seq, KV head) reads.
//   sink, recent: pages always kept: the first `sink` pages (the attention-sink
//     tokens at the start) and the last `recent` pages (the newest tokens).
//   per_head: how the G query heads' bounds combine into one ranking.
//     false: max over heads of the raw bound. A head with large scores
//            (a "loud" head) dominates; a quiet head's important page loses.
//     true:  max over heads of the page's estimated softmax share for that
//            head, log p_h(page) = scale * bound_h(page) - logsumexp over
//            pages of scale * bound_h. A page is kept if it matters to ANY
//            head. A flat head (weight spread over every page) gives each page
//            only ~1/P, so it can't crowd out a peaky head's key page.
struct QuestPolicy {
    int sink = 1, recent = 4;
    bool per_head = true;
};
constexpr QuestPolicy kQuestV1{0, 0, false};  // first version: max over heads, nothing forced

// Combine per-head bounds [pairs][G][P] into one score per page [pairs][P]
// (forced pages = +inf); the selection is the top k of these. `scale` is the
// attention scale (1/sqrt(D)), which turns bounds into logits.
inline std::vector<float> page_scores(const std::vector<float>& per_head, size_t pairs, int G, int P,
                                      const QuestPolicy& pol, float scale) {
    std::vector<float> out(pairs * P);
    for (size_t pr = 0; pr < pairs; ++pr) {
        float lse[64];  // per head: logsumexp over pages of scale * bound
        for (int g = 0; g < G; ++g) {
            const float* bd = per_head.data() + (pr * G + g) * P;
            float mx = -INFINITY;
            for (int pg = 0; pg < P; ++pg) mx = std::max(mx, scale * bd[pg]);
            double sum = 0;
            for (int pg = 0; pg < P; ++pg) sum += std::exp(double(scale * bd[pg] - mx));
            lse[g] = mx + float(std::log(sum));
        }
        for (int pg = 0; pg < P; ++pg) {
            float sc = -INFINITY;
            for (int g = 0; g < G; ++g) {
                const float bd = per_head[(pr * G + g) * P + pg];
                sc = std::max(sc, pol.per_head ? scale * bd - lse[g] : bd);
            }
            if (pg < pol.sink || pg >= P - pol.recent) sc = INFINITY;
            out[pr * P + pg] = sc;
        }
    }
    return out;
}

// bounds [B*Hkv][pages]: max over the pair's query heads (the v1 ranking).
template <class TQ>
std::vector<float> page_bounds(const Shape& s, const TQ* Q, const std::vector<uint16_t>& kmin,
                               const std::vector<uint16_t>& kmax, int page) {
    return page_scores(page_bounds_per_head(s, Q, kmin, kmax, page), size_t(s.B) * s.Hkv, s.group(),
                       num_pages(s.L, page), kQuestV1, s.scale());
}

// Indices of the k largest bounds of each pair (any order within a pair; ties by lower index).
inline std::vector<int> top_k_pages(const std::vector<float>& bounds, size_t pairs, int P, int k) {
    std::vector<int> out(pairs * k);
    std::vector<int> idx(P);
    for (size_t pr = 0; pr < pairs; ++pr) {
        std::iota(idx.begin(), idx.end(), 0);
        const float* bd = bounds.data() + pr * P;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
            return bd[a] != bd[b] ? bd[a] > bd[b] : a < b;
        });
        std::copy(idx.begin(), idx.begin() + k, out.begin() + pr * k);
    }
    return out;
}

// Exact attention restricted to the keys of the given pages (k per (seq, KV head)).
template <class TQ, class T>
void decode_attention_pages(const Shape& s, const TQ* Q, const T* K, const T* V, const int* pages,
                            int k, int page, float* O) {
    const int G = s.group();
    std::vector<int> rows;
    for (int b = 0; b < s.B; ++b)
        for (int h = 0; h < s.Hq; ++h) {
            const int kvh = h / G;
            const size_t pr = size_t(b) * s.Hkv + kvh;
            rows.clear();
            for (int j = 0; j < k; ++j)
                for (int t = pages[pr * k + j] * page; t < std::min(s.L, (pages[pr * k + j] + 1) * page); ++t)
                    rows.push_back(t);
            const TQ* q = Q + (size_t(b) * s.Hq + h) * s.D;
            float m = -INFINITY, l = 0;
            std::vector<float> acc(s.D, 0.f);
            for (int t : rows) {
                const T* kk = K + (pr * s.L + t) * s.D;
                const T* vv = V + (pr * s.L + t) * s.D;
                float dot = 0;
                for (int d = 0; d < s.D; ++d) dot += float(q[d]) * float(kk[d]);
                const float sc = dot * s.scale(), mn = std::max(m, sc);
                const float c = std::exp(m - mn), e = std::exp(sc - mn);
                l = l * c + e;
                for (int d = 0; d < s.D; ++d) acc[d] = acc[d] * c + e * float(vv[d]);
                m = mn;
            }
            float* o = O + (size_t(b) * s.Hq + h) * s.D;
            for (int d = 0; d < s.D; ++d) o[d] = acc[d] / l;
        }
}

// Share of each query head's dense softmax weight that falls inside the selected
// pages (1.0 = the sparse read lost nothing). Returns one value per (seq, q head).
template <class TQ, class T>
std::vector<float> attention_mass(const Shape& s, const TQ* Q, const T* K, const int* pages, int k,
                                  int page) {
    const int G = s.group(), P = num_pages(s.L, page);
    std::vector<float> out(size_t(s.B) * s.Hq), score(s.L);
    std::vector<char> sel(P);
    for (int b = 0; b < s.B; ++b)
        for (int h = 0; h < s.Hq; ++h) {
            const int kvh = h / G;
            const size_t pr = size_t(b) * s.Hkv + kvh;
            std::fill(sel.begin(), sel.end(), 0);
            for (int j = 0; j < k; ++j) sel[pages[pr * k + j]] = 1;
            const TQ* q = Q + (size_t(b) * s.Hq + h) * s.D;
            float mx = -INFINITY;
            for (int t = 0; t < s.L; ++t) {
                const T* kk = K + (pr * s.L + t) * s.D;
                float dot = 0;
                for (int d = 0; d < s.D; ++d) dot += float(q[d]) * float(kk[d]);
                score[t] = dot * s.scale();
                mx = std::max(mx, score[t]);
            }
            double all = 0, in = 0;
            for (int t = 0; t < s.L; ++t) {
                const double e = std::exp(double(score[t] - mx));
                all += e;
                if (sel[t / page]) in += e;
            }
            out[size_t(b) * s.Hq + h] = float(in / all);
        }
    return out;
}

}  // namespace inferlab
