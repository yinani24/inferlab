// Decode attention kernels for NVIDIA T4 (sm_75), ported from kernels/metal/attention.metal.
// Layouts and math: kernels/common/attention_ref.hpp.
//
//   v0_naive    one thread per (seq, q head), walks the whole cache alone
//   v1_warp     one block per (seq, q head); 32 lanes split a 128-dim row
//               (4 values each, one coalesced 256-byte load per row), 8 warps
//               split the keys, then merge through shared memory
//   v2_gqa      one block per (seq, KV head): each K/V row is loaded once and
//               used by all G = 4 query heads that share it
//   v3_split    v2 + split the sequence across blocks (flash-decoding); a small
//               reduce kernel merges the partial softmaxes
//   v4_unroll   v3 + each warp keeps U rows of K and V loading at once
//   v5_int8kv   v4 reading an int8 KV cache (one float scale per row): 1.94x fewer bytes
//   v6_tile     softmax max updated once per 4-row tile, exps as ex2 (log2 domain)
//   v7_xred     one butterfly sums a tile's 16 dot products: 16 shuffles, not 80
//   v8_cvt      v7 on int8 with int8 -> float by byte permute instead of I2F
//   v9_pf       v7 + prefetch: the next tile's loads are in flight during this tile's math
//   v9_fuse     v7 + the last block of each (seq, KV head) merges the splits: no reduce kernel
//
// Every kernel uses the same online-softmax update for a new score s:
//   m' = max(m, s);  c = exp(m - m');  e = exp(s - m');  l = l*c + e;  acc = acc*c + e*v
#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace attn {

constexpr int D = 128;          // head dim: each lane owns 4 of the 128 values
constexpr int G = 4;            // query heads per KV head (Qwen3-4B / 8B: 32 / 8)
constexpr int NW = 8;           // warps per block
constexpr int THREADS = 32 * NW;
constexpr float NEG_BIG = -1e30f;  // finite "-inf": exp(NEG_BIG - x) = 0 without NaNs

struct Params {
    int B, Hq, Hkv, L;
    float scale;  // 1 / sqrt(D)
    int chunk;    // v3+: keys per split
    int splits;   // v3+: splits per (seq, KV head)
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 4 halves (8 bytes) -> float4
__device__ __forceinline__ float4 load4(const half* p) {
    const uint2 u = __ldcs(reinterpret_cast<const uint2*>(p));
    half2 a, b;
    memcpy(&a, &u.x, 4);
    memcpy(&b, &u.y, 4);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

// 4 int8 (4 bytes) -> float4
__device__ __forceinline__ float4 load4(const int8_t* p) {
    const char4 c = __ldcs(reinterpret_cast<const char4*>(p));
    return make_float4(c.x, c.y, c.z, c.w);
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 fma4(float e, float4 v, float4 acc, float c) {
    return make_float4(acc.x * c + e * v.x, acc.y * c + e * v.y, acc.z * c + e * v.z, acc.w * c + e * v.w);
}

// ---------------------------------------------------------------- v0
// One thread per (seq, q head). acc[128] doesn't fit in registers and spills,
// and the 32 threads of a warp read 32 unrelated rows: slow on purpose.
__global__ void attn_v0_naive(const half* __restrict__ Q, const half* __restrict__ K,
                              const half* __restrict__ V, float* __restrict__ O, Params p) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.B * p.Hq) return;
    const int b = gid / p.Hq, h = gid % p.Hq, kvh = h / (p.Hq / p.Hkv);
    const half* q = Q + size_t(gid) * D;
    const size_t base = (size_t(b) * p.Hkv + kvh) * p.L * D;
    float acc[D];
    for (int d = 0; d < D; ++d) acc[d] = 0.f;
    float m = NEG_BIG, l = 0.f;
    for (int t = 0; t < p.L; ++t) {
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += __half2float(q[d]) * __half2float(K[base + size_t(t) * D + d]);
        s *= p.scale;
        const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
        l = l * c + e;
        for (int d = 0; d < D; ++d) acc[d] = acc[d] * c + e * __half2float(V[base + size_t(t) * D + d]);
        m = mn;
    }
    for (int d = 0; d < D; ++d) O[size_t(gid) * D + d] = acc[d] / l;
}

// ---------------------------------------------------------------- v1
// Block per (seq, q head). Warp w takes keys w, w+8, ...; lane i holds dims
// 4i..4i+3, so one row is one 256-byte coalesced load across the warp and the
// q.k dot product is a 5-step warp shuffle sum.
__global__ void __launch_bounds__(THREADS)
attn_v1_warp(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
             float* __restrict__ O, Params p) {
    const int hg = blockIdx.x, b = hg / p.Hq, h = hg % p.Hq, kvh = h / (p.Hq / p.Hkv);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 q = load4(Q + size_t(hg) * D + 4 * lane);
    q = make_float4(q.x * p.scale, q.y * p.scale, q.z * p.scale, q.w * p.scale);
    const size_t base = (size_t(b) * p.Hkv + kvh) * p.L * D + 4 * lane;
    float m = NEG_BIG, l = 0.f;
    float4 acc = make_float4(0, 0, 0, 0);
    for (int t = warp; t < p.L; t += NW) {
        const float s = warp_sum(dot4(q, load4(K + base + size_t(t) * D)));
        const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
        l = l * c + e;
        acc = fma4(e, load4(V + base + size_t(t) * D), acc, c);
        m = mn;
    }
    __shared__ float tm[NW], tl[NW];
    __shared__ float4 tacc[NW][32];
    if (lane == 0) { tm[warp] = m; tl[warp] = l; }
    tacc[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;
    float M = NEG_BIG;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, tm[i]);
    float Lsum = 0.f;
    float4 A = make_float4(0, 0, 0, 0);
    for (int i = 0; i < NW; ++i) {
        const float w = __expf(tm[i] - M);  // rescale warp i's state to the common max
        Lsum += tl[i] * w;
        A = fma4(w, tacc[i][lane], A, 1.f);
    }
    reinterpret_cast<float4*>(O + size_t(hg) * D)[lane] =
        make_float4(A.x / Lsum, A.y / Lsum, A.z / Lsum, A.w / Lsum);
}

// ---------------------------------------------------------------- v2 / v3 / v4 / v5 core
// Scans keys [t0, t1) of one (seq, KV head) for its G query heads. U rows are
// loaded before any math (more memory requests in flight). Leaves each warp's
// (m, l, acc) per head in shared memory; warp g < G then merges head g.
// T = half (fp16 cache) or int8_t (int8 cache, scales Ks/Vs per row).
struct Smem {
    float m[NW][G], l[NW][G];
    float4 acc[NW][G][32];
};

template <typename T, int U>
__device__ __forceinline__ void gqa_scan(const half* __restrict__ Q, const T* __restrict__ K,
                                         const T* __restrict__ V, const float* __restrict__ Ks,
                                         const float* __restrict__ Vs, const Params& p, int b,
                                         int kvh, int t0, int t1, Smem& sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 q[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g] = load4(Q + (size_t(b) * p.Hq + kvh * G + g) * D + 4 * lane);
        q[g] = make_float4(q[g].x * p.scale, q[g].y * p.scale, q[g].z * p.scale, q[g].w * p.scale);
    }
    float m[G], l[G];
    float4 acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = NEG_BIG; l[g] = 0.f; acc[g] = make_float4(0, 0, 0, 0); }

    const size_t row0 = (size_t(b) * p.Hkv + kvh) * p.L;  // first row of this (seq, KV head)
    auto step = [&](float4 kk, float4 vv, float ks, float vs) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float s = warp_sum(dot4(q[g], kk)) * ks;
            const float mn = fmaxf(m[g], s), c = __expf(m[g] - mn), e = __expf(s - mn);
            l[g] = l[g] * c + e;
            acc[g] = fma4(e * vs, vv, acc[g], c);
            m[g] = mn;
        }
    };
    constexpr bool Q8 = sizeof(T) == 1;
    int t = t0 + warp;
    for (; t + (U - 1) * NW < t1; t += U * NW) {  // main loop: all U loads, then the math
        float4 kk[U], vv[U];
        float ks[U], vs[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t r = row0 + t + u * NW;
            kk[u] = load4(K + r * D + 4 * lane);
            vv[u] = load4(V + r * D + 4 * lane);
            ks[u] = Q8 ? Ks[r] : 1.f;
            vs[u] = Q8 ? Vs[r] : 1.f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) step(kk[u], vv[u], ks[u], vs[u]);
    }
    for (; t < t1; t += NW) {  // tail
        const size_t r = row0 + t;
        step(load4(K + r * D + 4 * lane), load4(V + r * D + 4 * lane), Q8 ? Ks[r] : 1.f, Q8 ? Vs[r] : 1.f);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) { sm.m[warp][g] = m[g]; sm.l[warp][g] = l[g]; }
        sm.acc[warp][g][lane] = acc[g];
    }
    __syncthreads();
}

// Warp g merges the NW partial states of head g: (M, Lsum, unnormalised A).
__device__ __forceinline__ void gqa_merge(const Smem& sm, int g, float& M, float& Lsum, float4& A) {
    const int lane = threadIdx.x & 31;
    M = NEG_BIG;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, sm.m[i][g]);
    Lsum = 0.f;
    A = make_float4(0, 0, 0, 0);
    for (int i = 0; i < NW; ++i) {
        const float w = __expf(sm.m[i][g] - M);
        Lsum += sm.l[i][g] * w;
        A = fma4(w, sm.acc[i][g][lane], A, 1.f);
    }
}

// ---------------------------------------------------------------- v2
__global__ void __launch_bounds__(THREADS)
attn_v2_gqa(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
            float* __restrict__ O, Params p) {
    __shared__ Smem sm;
    const int b = blockIdx.x / p.Hkv, kvh = blockIdx.x % p.Hkv, warp = threadIdx.x >> 5;
    gqa_scan<half, 1>(Q, K, V, nullptr, nullptr, p, b, kvh, 0, p.L, sm);
    if (warp >= G) return;
    float M, Lsum;
    float4 A;
    gqa_merge(sm, warp, M, Lsum, A);
    const size_t h = size_t(b) * p.Hq + kvh * G + warp;
    reinterpret_cast<float4*>(O + h * D)[threadIdx.x & 31] =
        make_float4(A.x / Lsum, A.y / Lsum, A.z / Lsum, A.w / Lsum);
}

// ---------------------------------------------------------------- v3 / v4 / v5
// Grid: B * Hkv * splits blocks. Each writes one partial per (q head, split):
//   Pm, Pl [B*Hq][splits]    running max and sum
//   Pacc   [B*Hq][splits][D] unnormalised weighted sum of V
template <typename T, int U>
__global__ void __launch_bounds__(THREADS)
attn_split(const half* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
           const float* __restrict__ Ks, const float* __restrict__ Vs, Params p,
           float* __restrict__ Pm, float* __restrict__ Pl, float4* __restrict__ Pacc) {
    __shared__ Smem sm;
    const int split = blockIdx.x % p.splits, pair = blockIdx.x / p.splits;
    const int b = pair / p.Hkv, kvh = pair % p.Hkv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = split * p.chunk, t1 = min(p.L, t0 + p.chunk);
    gqa_scan<T, U>(Q, K, V, Ks, Vs, p, b, kvh, t0, t1, sm);
    if (warp >= G) return;
    float M, Lsum;
    float4 A;
    gqa_merge(sm, warp, M, Lsum, A);
    const size_t slot = (size_t(b) * p.Hq + kvh * G + warp) * p.splits + split;
    if (lane == 0) { Pm[slot] = M; Pl[slot] = Lsum; }
    Pacc[slot * 32 + lane] = A;
}

// Grid: B * Hq blocks of 32 threads: merge the splits of one query head.
__global__ void attn_reduce(Params p, const float* __restrict__ Pm, const float* __restrict__ Pl,
                            const float4* __restrict__ Pacc, float* __restrict__ O) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const size_t first = size_t(h) * p.splits;
    float M = NEG_BIG;
    for (int s = 0; s < p.splits; ++s) M = fmaxf(M, Pm[first + s]);
    float Lsum = 0.f;
    float4 A = make_float4(0, 0, 0, 0);
    for (int s = 0; s < p.splits; ++s) {
        const float w = __expf(Pm[first + s] - M);
        Lsum += Pl[first + s] * w;
        A = fma4(w, Pacc[(first + s) * 32 + lane], A, 1.f);
    }
    reinterpret_cast<float4*>(O + size_t(h) * D)[lane] =
        make_float4(A.x / Lsum, A.y / Lsum, A.z / Lsum, A.w / Lsum);
}

// ================================================================ v6 / v7 / v8: cut the math per row
// v5 on an int8 cache ran at ~33% of the bandwidth ceiling: it ran out of ALU,
// not bytes. Per K/V row a warp did 20 shuffles (4 heads x 5-step warp_sum),
// 8 exp, a full rescale of acc, and 8 quarter-speed int->float conversions.
//
//   v6_tile  score a tile of U = 4 rows first, then update the softmax max once
//            per tile: exp per row per head 2 -> 1.25, acc rescales 4 -> 1.
//            Scores live in the log2 domain (q is pre-scaled by log2 e), so
//            each exp is one ex2.approx instruction.
//   v7_xred  the 16 partial dots of a tile (4 rows x 4 heads) are summed by one
//            butterfly that halves the value count each step: 8+4+2+1+1 = 16
//            shuffles instead of 16 x 5 = 80. Afterwards lane i owns the score
//            of (row, head) = ((i >> 3) & 3, (i >> 1) & 3), does that one exp,
//            and the e-weights are broadcast back for the V update.
//   v8_cvt   int8 -> float by byte-permuting each byte under 0x4B000000 (the
//            float 2^23) and subtracting: two full-speed ops instead of one
//            quarter-speed I2F.
//
// All three use the same split + reduce structure as v3, with a log2-domain reduce.
constexpr float LOG2E = 1.4426950408889634f;
constexpr int TU = 4;  // rows per warp tile; TU * G = 16 partial dots per lane

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Raw bytes a lane loads for its 4 values of one row (converted at use, so
// the U rows in flight cost 2 registers each for fp16 and 1 for int8).
__device__ __forceinline__ uint2 load_raw(const half* p) { return __ldcs(reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ unsigned load_raw(const int8_t* p) { return __ldcs(reinterpret_cast<const unsigned*>(p)); }

template <bool FAST>
__device__ __forceinline__ float4 to_f4(uint2 u) {
    half2 a, b;
    memcpy(&a, &u.x, 4);
    memcpy(&b, &u.y, 4);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

template <bool FAST>
__device__ __forceinline__ float4 to_f4(unsigned w) {
    if constexpr (FAST) {
        // byte b (signed v) -> unsigned v + 128 -> float bits 0x4B0000xx = 2^23 + v + 128
        const unsigned x = w ^ 0x80808080u;
        constexpr float BIAS = 8388608.f + 128.f;
        return make_float4(__int_as_float(__byte_perm(x, 0x4B000000u, 0x7440)) - BIAS,
                           __int_as_float(__byte_perm(x, 0x4B000000u, 0x7441)) - BIAS,
                           __int_as_float(__byte_perm(x, 0x4B000000u, 0x7442)) - BIAS,
                           __int_as_float(__byte_perm(x, 0x4B000000u, 0x7443)) - BIAS);
    } else {
        char4 c;
        memcpy(&c, &w, 4);
        return make_float4(c.x, c.y, c.z, c.w);
    }
}

// Sum 16 per-lane values across the warp. Each step trades half the values with
// the partner lane and keeps the other half: 16 -> 8 -> 4 -> 2 -> 1, then one
// final xor-1. Lane i ends with the total of value ((i >> 1) & 15).
template <int O>  // O = partner distance = number of values going in
__device__ __forceinline__ void xstep(float (&v)[16], int lane) {
    const bool up = lane & O;
#pragma unroll
    for (int i = 0; i < O / 2; ++i) {
        const float send = up ? v[i] : v[i + O / 2];
        const float keep = up ? v[i + O / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}

__device__ __forceinline__ float xreduce16(float (&v)[16]) {
    const int lane = threadIdx.x & 31;
    xstep<16>(v, lane);  // 16 values -> 8
    xstep<8>(v, lane);   //  8 -> 4
    xstep<4>(v, lane);   //  4 -> 2
    xstep<2>(v, lane);   //  2 -> 1
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}

// Same split layout as attn_split; XRED picks v7's reduction, FAST v8's int8 convert.
template <typename T, bool XRED, bool FAST>
__global__ void __launch_bounds__(THREADS)
attn_tile(const half* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
          const float* __restrict__ Ks, const float* __restrict__ Vs, Params p,
          float* __restrict__ Pm, float* __restrict__ Pl, float4* __restrict__ Pacc) {
    __shared__ Smem sm;
    constexpr bool Q8 = sizeof(T) == 1;
    const int split = blockIdx.x % p.splits, pair = blockIdx.x / p.splits;
    const int b = pair / p.Hkv, kvh = pair % p.Hkv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = split * p.chunk, t1 = min(p.L, t0 + p.chunk);
    const size_t row0 = (size_t(b) * p.Hkv + kvh) * p.L;

    float4 q[G], acc[G];
    const float qs = p.scale * LOG2E;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g] = load4(Q + (size_t(b) * p.Hq + kvh * G + g) * D + 4 * lane);
        q[g] = make_float4(q[g].x * qs, q[g].y * qs, q[g].z * qs, q[g].w * qs);
        acc[g] = make_float4(0, 0, 0, 0);
    }
    // v6: every lane keeps (m, l) for all 4 heads. v7: lane keeps them for its own
    // head mg only, l counting only the rows of its own tile slot mu.
    float m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = NEG_BIG; l[g] = 0.f; }
    const int mg = (lane >> 1) & 3, mu = (lane >> 3) & 3;

    for (int t = t0 + warp; t < t1; t += TU * NW) {
        using Raw = decltype(load_raw(K));
        Raw kr[TU], vr[TU];
        bool ok[TU];
#pragma unroll
        for (int u = 0; u < TU; ++u) {
            const int tt = t + u * NW;
            ok[u] = tt < t1;
            const size_t r = row0 + (ok[u] ? tt : t1 - 1);  // clamp: masked rows get weight 0
            kr[u] = load_raw(K + r * D + 4 * lane);
            vr[u] = load_raw(V + r * D + 4 * lane);
        }
        if constexpr (!XRED) {
            float ks[TU], vs[TU];
#pragma unroll
            for (int u = 0; u < TU; ++u) {
                const size_t r = row0 + (ok[u] ? t + u * NW : t1 - 1);
                ks[u] = Q8 ? Ks[r] : 1.f;
                vs[u] = Q8 ? Vs[r] : 1.f;
            }
            float4 kf[TU], vf[TU];
#pragma unroll
            for (int u = 0; u < TU; ++u) { kf[u] = to_f4<FAST>(kr[u]); vf[u] = to_f4<FAST>(vr[u]); }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float s[TU], mt = NEG_BIG;
#pragma unroll
                for (int u = 0; u < TU; ++u) {
                    s[u] = ok[u] ? warp_sum(dot4(q[g], kf[u])) * ks[u] : NEG_BIG;
                    mt = fmaxf(mt, s[u]);
                }
                const float mn = fmaxf(m[g], mt), c = ex2(m[g] - mn);
                l[g] *= c;
                acc[g] = make_float4(acc[g].x * c, acc[g].y * c, acc[g].z * c, acc[g].w * c);
#pragma unroll
                for (int u = 0; u < TU; ++u) {
                    const float e = ok[u] ? ex2(s[u] - mn) : 0.f;
                    l[g] += e;
                    acc[g] = fma4(e * vs[u], vf[u], acc[g], 1.f);
                }
                m[g] = mn;
            }
        } else {
            float v[16];  // index u * G + g
#pragma unroll
            for (int u = 0; u < TU; ++u) {
                const float4 kf = to_f4<FAST>(kr[u]);
#pragma unroll
                for (int g = 0; g < G; ++g) v[u * G + g] = dot4(q[g], kf);
            }
            const float red = xreduce16(v);  // score of (mu, mg), before the row scale
            const bool mine_ok = t + mu * NW < t1;
            const size_t rm = row0 + (mine_ok ? t + mu * NW : t1 - 1);
            const float sc = mine_ok ? red * (Q8 ? Ks[rm] : 1.f) : NEG_BIG;
            float mt = fmaxf(sc, __shfl_xor_sync(0xffffffffu, sc, 8));  // max over the 4 rows
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 16));
            const float mn = fmaxf(m[0], mt), c = ex2(m[0] - mn);
            const float e = mine_ok ? ex2(sc - mn) : 0.f;
            l[0] = l[0] * c + e;
            m[0] = mn;
            const float w = e * (Q8 ? Vs[rm] : 1.f);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float cg = __shfl_sync(0xffffffffu, c, g << 1);
                acc[g] = make_float4(acc[g].x * cg, acc[g].y * cg, acc[g].z * cg, acc[g].w * cg);
            }
#pragma unroll
            for (int u = 0; u < TU; ++u) {
                const float4 vf = to_f4<FAST>(vr[u]);
#pragma unroll
                for (int g = 0; g < G; ++g)
                    acc[g] = fma4(__shfl_sync(0xffffffffu, w, (u << 3) | (g << 1)), vf, acc[g], 1.f);
            }
        }
    }

    if constexpr (XRED) {
        // l[0] covers only this lane's tile slot: add the other 3 slots of the same head
        float lt = l[0] + __shfl_xor_sync(0xffffffffu, l[0], 8);
        lt += __shfl_xor_sync(0xffffffffu, lt, 16);
        if ((lane & 0x19) == 0) { sm.m[warp][mg] = m[0]; sm.l[warp][mg] = lt; }  // lanes 0, 2, 4, 6
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g)
            if (lane == 0) { sm.m[warp][g] = m[g]; sm.l[warp][g] = l[g]; }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) sm.acc[warp][g][lane] = acc[g];
    __syncthreads();
    if (warp >= G) return;

    const int g = warp;  // warp g merges head g's 8 warp partials (log2 domain)
    float M = NEG_BIG;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, sm.m[i][g]);
    float Lsum = 0.f;
    float4 A = make_float4(0, 0, 0, 0);
    for (int i = 0; i < NW; ++i) {
        const float wi = ex2(sm.m[i][g] - M);
        Lsum += sm.l[i][g] * wi;
        A = fma4(wi, sm.acc[i][g][lane], A, 1.f);
    }
    const size_t slot = (size_t(b) * p.Hq + kvh * G + g) * p.splits + split;
    if (lane == 0) { Pm[slot] = M; Pl[slot] = Lsum; }
    Pacc[slot * 32 + lane] = A;
}

// attn_reduce for partials whose max is in the log2 domain.
__global__ void attn_reduce_log2(Params p, const float* __restrict__ Pm, const float* __restrict__ Pl,
                                 const float4* __restrict__ Pacc, float* __restrict__ O) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const size_t first = size_t(h) * p.splits;
    float M = NEG_BIG;
    for (int s = 0; s < p.splits; ++s) M = fmaxf(M, Pm[first + s]);
    float Lsum = 0.f;
    float4 A = make_float4(0, 0, 0, 0);
    for (int s = 0; s < p.splits; ++s) {
        const float w = ex2(Pm[first + s] - M);
        Lsum += Pl[first + s] * w;
        A = fma4(w, Pacc[(first + s) * 32 + lane], A, 1.f);
    }
    reinterpret_cast<float4*>(O + size_t(h) * D)[lane] =
        make_float4(A.x / Lsum, A.y / Lsum, A.z / Lsum, A.w / Lsum);
}

// ================================================================ v9: overlap loads with math, fuse the merge
// v7's loop takes turns: load a tile of TU rows, wait, do the math, load the next.
// Other warps on the SM hide some of that wait, but each warp still has nothing
// in flight while it does its own math.
//
//   PF    (prefetch, register double buffering) issue tile N+1's loads, then do
//         tile N's math while they travel. Two tiles of raw bytes live in
//         registers: 8 more registers per thread for int8, 16 for fp16.
//         The int8 row scales are fetched with the tile, not mid-math.
//   FUSE  no second kernel: every block writes its partial (m, l, acc) as before,
//         then bumps a per-(seq, KV head) counter. The block that brings it to
//         `splits` is the last one, so all partials are in memory: it merges
//         them, writes O, and resets the counter for the next launch.
//
// Everything else (tiles, butterfly, log2-domain softmax) is v7.
template <typename T>
using RawT = decltype(load_raw(static_cast<const T*>(nullptr)));

template <typename T>
struct Tile {
    RawT<T> k[TU], v[TU];  // this lane's 4 values of TU rows, not yet converted
    float ks, vs;          // int8: scales of the row whose score this lane owns
};

// Rows past t1 are clamped to t1 - 1 (a valid row; masked out by the caller).
template <typename T>
__device__ __forceinline__ void fetch_tile(Tile<T>& tl, const T* __restrict__ K, const T* __restrict__ V,
                                           const float* __restrict__ Ks, const float* __restrict__ Vs,
                                           size_t row0, int t, int t1, int lane, int mu) {
#pragma unroll
    for (int u = 0; u < TU; ++u) {
        const size_t r = row0 + min(t + u * NW, t1 - 1);
        tl.k[u] = load_raw(K + r * D + 4 * lane);
        tl.v[u] = load_raw(V + r * D + 4 * lane);
    }
    if constexpr (sizeof(T) == 1) {
        const size_t r = row0 + min(t + mu * NW, t1 - 1);
        tl.ks = __ldcs(Ks + r);
        tl.vs = __ldcs(Vs + r);
    } else {
        tl.ks = tl.vs = 1.f;
    }
}

template <typename T, bool PF, bool FUSE>
__global__ void __launch_bounds__(THREADS)
attn_v9(const half* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
        const float* __restrict__ Ks, const float* __restrict__ Vs, Params p, float* __restrict__ Pm,
        float* __restrict__ Pl, float4* __restrict__ Pacc, float* __restrict__ O,
        unsigned* __restrict__ counters) {
    __shared__ Smem sm;
    __shared__ bool last;
    const int split = blockIdx.x % p.splits, pair = blockIdx.x / p.splits;
    const int b = pair / p.Hkv, kvh = pair % p.Hkv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = split * p.chunk, t1 = min(p.L, t0 + p.chunk);
    const size_t row0 = (size_t(b) * p.Hkv + kvh) * p.L;

    float4 q[G], acc[G];
    const float qs = p.scale * LOG2E;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g] = load4(Q + (size_t(b) * p.Hq + kvh * G + g) * D + 4 * lane);
        q[g] = make_float4(q[g].x * qs, q[g].y * qs, q[g].z * qs, q[g].w * qs);
        acc[g] = make_float4(0, 0, 0, 0);
    }
    // as v7: lane owns the score of (row slot mu, head mg) in every tile
    float m = NEG_BIG, l = 0.f;
    const int mg = (lane >> 1) & 3, mu = (lane >> 3) & 3;

    Tile<T> cur;
    int t = t0 + warp;
    if constexpr (PF) fetch_tile(cur, K, V, Ks, Vs, row0, t, t1, lane, mu);  // tile 0 before the loop
    for (; t < t1; t += TU * NW) {
        Tile<T> nxt;
        if constexpr (PF) fetch_tile(nxt, K, V, Ks, Vs, row0, t + TU * NW, t1, lane, mu);  // in flight during the math
        else fetch_tile(cur, K, V, Ks, Vs, row0, t, t1, lane, mu);                       // load, then wait

        float v[16];  // index u * G + g
#pragma unroll
        for (int u = 0; u < TU; ++u) {
            const float4 kf = to_f4<false>(cur.k[u]);
#pragma unroll
            for (int g = 0; g < G; ++g) v[u * G + g] = dot4(q[g], kf);
        }
        const float red = xreduce16(v);
        const bool mine_ok = t + mu * NW < t1;
        const float sc = mine_ok ? red * cur.ks : NEG_BIG;
        float mt = fmaxf(sc, __shfl_xor_sync(0xffffffffu, sc, 8));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 16));
        const float mn = fmaxf(m, mt), c = ex2(m - mn);
        const float e = mine_ok ? ex2(sc - mn) : 0.f;
        l = l * c + e;
        m = mn;
        const float w = e * cur.vs;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float cg = __shfl_sync(0xffffffffu, c, g << 1);
            acc[g] = make_float4(acc[g].x * cg, acc[g].y * cg, acc[g].z * cg, acc[g].w * cg);
        }
#pragma unroll
        for (int u = 0; u < TU; ++u) {
            const float4 vf = to_f4<false>(cur.v[u]);
#pragma unroll
            for (int g = 0; g < G; ++g)
                acc[g] = fma4(__shfl_sync(0xffffffffu, w, (u << 3) | (g << 1)), vf, acc[g], 1.f);
        }
        if constexpr (PF) cur = nxt;
    }

    // merge the 8 warps of this block (as v7), every thread reaching each barrier
    float lt = l + __shfl_xor_sync(0xffffffffu, l, 8);
    lt += __shfl_xor_sync(0xffffffffu, lt, 16);
    if ((lane & 0x19) == 0) { sm.m[warp][mg] = m; sm.l[warp][mg] = lt; }
#pragma unroll
    for (int g = 0; g < G; ++g) sm.acc[warp][g][lane] = acc[g];
    __syncthreads();
    const int g = warp;
    const size_t h = size_t(b) * p.Hq + kvh * G + g, first = h * p.splits;
    if (warp < G) {
        float M = NEG_BIG;
        for (int i = 0; i < NW; ++i) M = fmaxf(M, sm.m[i][g]);
        float Lsum = 0.f;
        float4 A = make_float4(0, 0, 0, 0);
        for (int i = 0; i < NW; ++i) {
            const float wi = ex2(sm.m[i][g] - M);
            Lsum += sm.l[i][g] * wi;
            A = fma4(wi, sm.acc[i][g][lane], A, 1.f);
        }
        if (lane == 0) { Pm[first + split] = M; Pl[first + split] = Lsum; }
        Pacc[(first + split) * 32 + lane] = A;
    }
    if constexpr (FUSE) {
        __threadfence();  // this block's partials reach L2 before the counter moves
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(&counters[pair], 1u) == unsigned(p.splits - 1);
            if (last) counters[pair] = 0;  // all splits have arrived: reset for the next launch
        }
        __syncthreads();
        if (!last || warp >= G) return;
        // the last block: merge every split of head g, reading through L2 (__ldcg)
        float M = NEG_BIG;
        for (int s = 0; s < p.splits; ++s) M = fmaxf(M, __ldcg(Pm + first + s));
        float Lsum = 0.f;
        float4 A = make_float4(0, 0, 0, 0);
        for (int s = 0; s < p.splits; ++s) {
            const float ws = ex2(__ldcg(Pm + first + s) - M);
            Lsum += __ldcg(Pl + first + s) * ws;
            A = fma4(ws, __ldcg(Pacc + (first + s) * 32 + lane), A, 1.f);
        }
        reinterpret_cast<float4*>(O + h * D)[lane] = make_float4(A.x / Lsum, A.y / Lsum, A.z / Lsum, A.w / Lsum);
    }
}

}  // namespace attn
