// v10: decode attention with the Q.K dot products on tensor cores (sm_75).
// Same split + log2-domain reduce structure as v7 (attention_kernels.cuh).
//
// Why: v7's int8 kernel reaches ~80% of the bandwidth ceiling and is still
// partly instruction-bound. Per 4 rows a lane did 64 multiply-adds for Q.K
// plus 16 butterfly shuffles to sum them across the warp.
//
// The trick: the G = 4 query heads that share a KV head form a small matrix,
// so Q.K for a tile of 8 keys is a matrix multiply
//     S[4 heads x 8 keys] = Q[4 x 128] * K^T[128 x 8]
// One mma.sync.m16n8k8 multiplies a 16x8 tile by an 8x8 tile, 8 dims at a
// time, summing inside the tensor core in fp32. 16 of them cover 128 dims.
//   M = 16 rows = heads (rows 4..15 are zero padding: free, we wait on memory)
//   N = 8 cols  = keys
//   K = 8       = head dims per instruction
// No shuffles are needed for the sums.
//
// Fragment layout (PTX ISA, m16n8k8 .f16), lane = 4*g + t (g = 0..7, t = 0..3):
//   A: a0 = Q[head g][k 2t, 2t+1]      a1 = row g+8 = 0 (padding)
//   B: b0 = K[key g][k 2t, 2t+1]
//   C: c0, c1 = S[head g][key 2t, 2t+1] c2, c3 = rows g+8 (padding, ignored)
// The 8 k-slots of one mma may be any 8 dims, as long as A and B agree on
// them. Lane t supplies k-slots 2t, 2t+1 for both A and B, so each lane loads
// a run of consecutive dims (one 16-byte load) and feeds word p of it to the
// p-th mma: piece s, word p covers dims start(s, t) + 2p, +1 (see dim_start).
//
// After the mma, lanes g < 4 hold the scores of head g for keys 2t, 2t+1. The
// softmax max per head needs only 2 shuffles (over t). P.V stays on CUDA cores
// (each lane owns 4 output dims, as in v7); the 8 keys x 4 heads weights reach
// every lane through 128 bytes of shared memory instead of 32 shuffles.
//
// int8 cache: K bytes become fp16 in registers by the 0x6400 trick: a byte
// v + 128 placed under the half exponent bits 0x64 reads as 1024 + v + 128,
// so subtracting 1152 gives v exactly (two byte permutes + one half2 sub per
// 4 values). The per-row K scale multiplies the score once.
//
// SPARSE (v11): the same kernel walks a list of 16-token pages instead of the
// whole cache; see attention_sparse.cuh.
#pragma once
#include <cstring>  // memcpy (bit casts)

#include "attention_kernels.cuh"

namespace attn {

constexpr int TK = 8;      // keys per warp tile (= mma N)
constexpr int PAGE = 16;   // v11 page size in tokens; must be a multiple of TK

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(0u), "r"(b0));
}

__device__ __forceinline__ uint32_t word(const uint4& u, int i) {
    return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w;
}

// First of the 8 consecutive dims that lane t feeds to mma piece s (0..3).
//   fp16: one 16-byte load = 8 dims, so piece s is load s: dims 32s + 8t.
//   int8: one 16-byte load = 16 dims = 2 pieces: dims 64(s/2) + 16t + 8(s%2).
template <typename T>
__device__ __forceinline__ int dim_start(int s, int t) {
    if constexpr (sizeof(T) == 2) return 32 * s + 8 * t;
    else return 64 * (s >> 1) + 16 * t + 8 * (s & 1);
}

// Raw K bytes one lane loads for its key of the tile.
template <typename T> struct KRaw;
template <> struct KRaw<half> { uint4 u[4]; };    // 4 x 8 dims
template <> struct KRaw<int8_t> { uint4 u[2]; };  // 2 x 16 dims

template <typename T>
__device__ __forceinline__ void load_k(KRaw<T>& kr, const T* row, int t) {
    if constexpr (sizeof(T) == 2) {
#pragma unroll
        for (int s = 0; s < 4; ++s) kr.u[s] = __ldcs(reinterpret_cast<const uint4*>(row + dim_start<T>(s, t)));
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) kr.u[h] = __ldcs(reinterpret_cast<const uint4*>(row + 64 * h + 16 * t));
    }
}

// B-fragment word p of piece s: 2 dims of this lane's key as half2.
template <typename T>
__device__ __forceinline__ uint32_t k_word(const KRaw<T>& kr, int s, int p) {
    if constexpr (sizeof(T) == 2) {
        return word(kr.u[s], p);
    } else {
        // piece s = bytes 8(s%2) .. +7 of load s/2; word p = dims 2p, 2p+1 of it
        const uint32_t w = word(kr.u[s >> 1], 2 * (s & 1) + (p >> 1)) ^ 0x80808080u;  // v + 128, unsigned
        const uint32_t h = __byte_perm(w, 0x64646464u, (p & 1) ? 0x5342 : 0x5140);
        half2 x;
        memcpy(&x, &h, 4);
        x = __hsub2(x, __float2half2_rn(1152.f));  // (1024 + v + 128) - 1152 = v, exact
        uint32_t r;
        memcpy(&r, &x, 4);
        return r;
    }
}

// Grid: B * Hkv * splits blocks of THREADS. Writes v7-style log2-domain partials;
// finish with attn_reduce_log2.
// Dense: keys [0, L) of each (seq, KV head). SPARSE: logical keys
// [0, kpages * PAGE) mapped through pages[pair * kpages + j / PAGE].
template <typename T, bool SPARSE>
__global__ void __launch_bounds__(THREADS)
attn_v10(const half* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
         const float* __restrict__ Ks, const float* __restrict__ Vs, Params p,
         const int* __restrict__ pages, int kpages,
         float* __restrict__ Pm, float* __restrict__ Pl, float4* __restrict__ Pacc) {
    __shared__ Smem sm;
    __shared__ __align__(16) float pw[NW][TK][G];  // per warp: e-weights [key][head]
    __shared__ __align__(16) float pc[NW][G];      // per warp: rescale factor per head
    constexpr bool Q8 = sizeof(T) == 1;
    const int split = blockIdx.x % p.splits, pair = blockIdx.x / p.splits;
    const int b = pair / p.Hkv, kvh = pair % p.Hkv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int Llog = SPARSE ? kpages * PAGE : p.L;  // logical keys this pair attends to
    const int t0 = split * p.chunk, t1 = min(Llog, t0 + p.chunk);
    const size_t row0 = (size_t(b) * p.Hkv + kvh) * p.L;
    const int* pg = SPARSE ? pages + size_t(pair) * kpages : nullptr;
    // physical row (within this pair) of logical key j; rows >= L are padding of a last page
    auto phys = [&](int j) -> int { return SPARSE ? pg[j / PAGE] * PAGE + j % PAGE : j; };

    // A fragments: Q[head g] for g < 4, zero rows for g = 4..7; 4 pieces x 4 words
    uint32_t qa[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 u = make_uint4(0, 0, 0, 0);
        if (g < G) u = *reinterpret_cast<const uint4*>(Q + (size_t(b) * p.Hq + kvh * G + g) * D + dim_start<T>(s, t));
#pragma unroll
        for (int w = 0; w < 4; ++w) qa[s][w] = word(u, w);
    }
    const float qs = p.scale * LOG2E;  // scores in the log2 domain, applied after the fp32 mma

    float4 acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = make_float4(0, 0, 0, 0);
    float m = NEG_BIG, l = 0.f;  // lanes g < 4: running max and (partial) sum of head g

    for (int kb = t0 + TK * warp; kb < t1; kb += TK * NW) {
        // tile base: logical keys kb .. kb+7 are physical rows pb .. pb+7 (a tile never crosses a page)
        const int pb = phys(kb);
        auto ok = [&](int n) { return kb + n < t1 && pb + n < p.L; };
        auto row = [&](int n) { return row0 + (ok(n) ? pb + n : (ok(0) ? pb : 0)); };

        // loads first: K for key g (B fragment), V for all 8 keys (CUDA-core P.V), scales
        KRaw<T> kr;
        load_k<T>(kr, K + row(g) * D, t);
        RawT<T> vr[TK];
#pragma unroll
        for (int n = 0; n < TK; ++n) vr[n] = load_raw(V + row(n) * D + 4 * lane);
        float ks0 = 1.f, ks1 = 1.f, vs0 = 1.f, vs1 = 1.f;
        if constexpr (Q8) {
            ks0 = __ldcs(Ks + row(2 * t));
            ks1 = __ldcs(Ks + row(2 * t + 1));
            vs0 = __ldcs(Vs + row(2 * t));
            vs1 = __ldcs(Vs + row(2 * t + 1));
        }

        // S = Q K^T on the tensor cores: 16 mma over the 128 dims
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int w = 0; w < 4; ++w) mma16816(c, qa[s][w], k_word<T>(kr, s, w));

        // online softmax for head g over keys 2t, 2t+1 (lanes g >= 4 compute padding, never stored)
        const float s0 = ok(2 * t) ? c[0] * qs * ks0 : NEG_BIG;
        const float s1 = ok(2 * t + 1) ? c[1] * qs * ks1 : NEG_BIG;
        float mt = fmaxf(s0, s1);
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));  // max over the 8 keys of the tile
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        const float mn = fmaxf(m, mt), cr = ex2(m - mn);
        // explicit zeros: a sparse tile past the cache end can be fully masked (mn = NEG_BIG)
        const float e0 = ok(2 * t) ? ex2(s0 - mn) : 0.f, e1 = ok(2 * t + 1) ? ex2(s1 - mn) : 0.f;
        l = l * cr + e0 + e1;
        m = mn;

        // hand the weights to every lane through shared memory
        if (g < G) {
            pw[warp][2 * t][g] = e0 * vs0;
            pw[warp][2 * t + 1][g] = e1 * vs1;
            if (t == 0) pc[warp][g] = cr;
        }
        __syncwarp();
        const float4 c4 = *reinterpret_cast<const float4*>(pc[warp]);
        acc[0] = make_float4(acc[0].x * c4.x, acc[0].y * c4.x, acc[0].z * c4.x, acc[0].w * c4.x);
        acc[1] = make_float4(acc[1].x * c4.y, acc[1].y * c4.y, acc[1].z * c4.y, acc[1].w * c4.y);
        acc[2] = make_float4(acc[2].x * c4.z, acc[2].y * c4.z, acc[2].z * c4.z, acc[2].w * c4.z);
        acc[3] = make_float4(acc[3].x * c4.w, acc[3].y * c4.w, acc[3].z * c4.w, acc[3].w * c4.w);
#pragma unroll
        for (int n = 0; n < TK; ++n) {
            const float4 w4 = *reinterpret_cast<const float4*>(pw[warp][n]);  // broadcast read
            const float4 vf = to_f4<false>(vr[n]);
            acc[0] = fma4(w4.x, vf, acc[0], 1.f);
            acc[1] = fma4(w4.y, vf, acc[1], 1.f);
            acc[2] = fma4(w4.z, vf, acc[2], 1.f);
            acc[3] = fma4(w4.w, vf, acc[3], 1.f);
        }
        __syncwarp();  // everyone has read pw/pc before the next tile overwrites them
    }

    // l was summed over this lane's 2 keys per tile: add the other 3 lanes of head g
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    if (g < G && t == 0) { sm.m[warp][g] = m; sm.l[warp][g] = l; }
#pragma unroll
    for (int h = 0; h < G; ++h) sm.acc[warp][h][lane] = acc[h];
    __syncthreads();
    if (warp >= G) return;

    const int hh = warp;  // warp hh merges head hh's 8 warp partials (log2 domain)
    float M = NEG_BIG;
    for (int i = 0; i < NW; ++i) M = fmaxf(M, sm.m[i][hh]);
    float Lsum = 0.f;
    float4 A = make_float4(0, 0, 0, 0);
    for (int i = 0; i < NW; ++i) {
        const float wi = ex2(sm.m[i][hh] - M);
        Lsum += sm.l[i][hh] * wi;
        A = fma4(wi, sm.acc[i][hh][lane], A, 1.f);
    }
    const size_t slot = (size_t(b) * p.Hq + kvh * G + hh) * p.splits + split;
    if (lane == 0) { Pm[slot] = M; Pl[slot] = Lsum; }
    Pacc[slot * 32 + lane] = A;
}

}  // namespace attn
