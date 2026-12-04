// v11: Quest-style sparse decode attention (sm_75). CPU reference: sparse_ref.hpp.
//
// Dense decode reads every K/V row of the cache on every step. Real attention
// is peaky: a few tokens (the first one, recent ones, a few relevant ones) get
// almost all the softmax weight. v11 reads only the pages likely to matter:
//
//   1. quest_score   per page of 16 tokens and per query head, an upper bound
//                    on q.k from the page's stored per-dimension key min / max
//                    (fp16): bound = sum_d max(q_d * min_d, q_d * max_d).
//                    Reads 512 bytes per page instead of the page's 4 KB (fp16)
//                    or 2 KB (int8) of K.
//                    quest_score<true> also writes per-block (max, sum of exp)
//                    records, so step 2 need not re-read the bounds for v2.
//   (1 and 2 also run as one launch, quest_fused: the last block of each pair
//    selects. Correct, but slower than two kernels.)
//   2. quest_select  one score per page from the 4 heads' bounds (the policy,
//                    see QuestPolicy in sparse_ref.hpp), first / last pages
//                    forced in, then the top-k pages per (seq, KV head).
//   3. attn_v10<T, true>  the tensor-core kernel over the selected pages only.
//   4. attn_reduce_log2   merge the splits, as for the dense kernels.
//
// Nothing is deleted from the cache (unlike H2O / SnapKV eviction): a page
// skipped this step can be picked next step. The loss is the softmax weight of
// the skipped pages; bench_sparse reports it as "attention mass kept".
//
// The summaries would be written once when a page fills up; the bench builds
// them on the host and times only the per-step work (1-4).
#pragma once
#include "attention_tc.cuh"

namespace attn {

// ---------------------------------------------------------------- shared pieces

// float -> uint32 with the same order (so radix select can compare bits)
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Online-softmax state (max m, sum s of exp(x - m)) of a set of values; merge another set in.
__device__ __forceinline__ void ms_merge(float& m, float& s, float m2, float s2) {
    const float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;  // both empty
    s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
    m = mn;
}

// Score one group of 4 pages of a pair: the butterfly leaves lane l holding the
// bound of page pg + ((l >> 3) & 3) for head (l >> 1) & 3 (lanes 2i, 2i+1 agree).
__device__ __forceinline__ float score4(const float4 (&q)[G], const half* Kmin, const half* Kmax, size_t base,
                                       int pg, int p1, int lane) {
    float v[16];  // index u * G + g
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const size_t r = (base + min(pg + u, p1 - 1)) * D + 4 * lane;
        const float4 lo = load4(Kmin + r), hi = load4(Kmax + r);
#pragma unroll
        for (int g = 0; g < G; ++g)
            v[u * G + g] = fmaxf(q[g].x * lo.x, q[g].x * hi.x) + fmaxf(q[g].y * lo.y, q[g].y * hi.y) +
                           fmaxf(q[g].z * lo.z, q[g].z * hi.z) + fmaxf(q[g].w * lo.w, q[g].w * hi.w);
    }
    return xreduce16(v);
}

// A page's selection key: v1 = max over heads of the raw bound; v2 (per_head) =
// max over heads of scale * bound - logsumexp; forced pages = +inf.
__device__ __forceinline__ uint32_t page_key(const float* bp, int P, int i, const float* lse, int sink, int recent,
                                             int per_head, float scale) {
    float sc = -INFINITY;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float bd = __ldcg(bp + g * P + i);  // via L2: in quest_fused, other blocks wrote these
        sc = fmaxf(sc, per_head ? scale * bd - lse[g] : bd);
    }
    return order_key(i < sink || i >= P - recent ? INFINITY : sc);
}

// Write the k largest of key[0..P) (shared memory) to out, unordered. NT threads.
// 8-bit radix select, 4 passes from the top byte down: each pass histograms the
// byte of the keys matching the prefix found so far, and one warp scans the 256
// bins for the byte of the k-th largest key. (The first version tested one bit
// per pass: 32 passes, 64 barriers.)
template <int NT>
__device__ void radix_topk(const uint32_t* key, int P, int k, int* __restrict__ out) {
    __shared__ int hist[256];
    __shared__ uint32_t s_bin;
    __shared__ int s_above, filled;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) filled = 0;
    uint32_t prefix = 0, mask = 0;
    int need = k;  // how many of the keys matching `prefix` are still to be taken
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < P; i += NT)
            if ((key[i] & mask) == prefix) atomicAdd(&hist[(key[i] >> shift) & 255], 1);
        __syncthreads();
        if (warp == 0) {  // lane l holds bins 255-8l .. 248-8l (descending); find the bin of the need-th key
            int c[8], cnt = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) cnt += c[j] = hist[255 - 8 * lane - j];
            int incl = cnt;  // keys in this lane's bins and every higher bin
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
            if (lane == __ffs(hit) - 1) {
                int run = incl - cnt;  // keys in higher bins
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (run + c[j] >= need) { s_bin = 255 - 8 * lane - j; s_above = run; break; }
                    run += c[j];
                }
            }
        }
        __syncthreads();
        prefix |= s_bin << shift;
        mask |= 0xffu << shift;
        need -= s_above;
    }
    // prefix = the k-th largest key: fewer than k keys are above it
    for (int i = threadIdx.x; i < P; i += NT)
        if (key[i] > prefix) out[atomicAdd(&filled, 1)] = i;
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += NT)
        if (key[i] == prefix) {
            const int slot = atomicAdd(&filled, 1);
            if (slot < k) out[slot] = i;
        }
}

// ---------------------------------------------------------------- two kernels

// The scoring work of one block. Block sb of a pair covers pages
// [sb * per, (sb+1) * per); each warp scores 4 pages at a time: 4 pages x 4
// heads = 16 partial sums per lane, summed by v7's butterfly. Writes bounds
// [pair][head][page]. With STATS it also keeps an online (max, sum of exp) of
// scale * bound per head over the block's pages and writes it to stats
// [pair][sblocks][G], so whoever selects can get each head's logsumexp by
// merging sblocks small records instead of re-reading every bound.
template <bool STATS>
__device__ __forceinline__ void score_block(const half* __restrict__ Q, const half* __restrict__ Kmin,
                                            const half* __restrict__ Kmax, const Params& p, int P, int sblocks,
                                            float* __restrict__ bounds, float2* __restrict__ stats) {
    const int pair = blockIdx.x / sblocks, sb = blockIdx.x % sblocks;
    const int b = pair / p.Hkv, kvh = pair % p.Hkv, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = (P + sblocks - 1) / sblocks, p0 = sb * per, p1 = min(P, p0 + per);
    float4 q[G];
#pragma unroll
    for (int g = 0; g < G; ++g) q[g] = load4(Q + (size_t(b) * p.Hq + kvh * G + g) * D + 4 * lane);
    const size_t base = size_t(pair) * P;  // bounds of head h of this pair start at base * G + h * P
    const int mu = (lane >> 3) & 3;
    float m = -INFINITY, s = 0.f;  // STATS: this lane's head, over the pages this lane wrote
    for (int pg = p0 + 4 * warp; pg < p1; pg += 4 * NW) {
        const float bd = score4(q, Kmin, Kmax, base, pg, p1, lane);
        if ((lane & 1) == 0 && pg + mu < p1) {
            bounds[(base * G + ((lane >> 1) & 3) * size_t(P)) + pg + mu] = bd;
            if (STATS) ms_merge(m, s, p.scale * bd, 1.f);
        }
    }
    if (!STATS) return;
    __shared__ float2 wst[NW][G];
    // per head: merge the lanes that share it (xor 8, 16 = other pages; odd lanes are empty)
#pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        if (o == 2 || o == 4) continue;  // those bits pick the head
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
        ms_merge(m, s, m2, s2);
    }
    if (lane < 2 * G && (lane & 1) == 0) wst[warp][lane >> 1] = make_float2(m, s);
    __syncthreads();
    if (threadIdx.x < G) {
        float bm = -INFINITY, bs = 0.f;
        for (int w = 0; w < NW; ++w) ms_merge(bm, bs, wst[w][threadIdx.x].x, wst[w][threadIdx.x].y);
        stats[(size_t(pair) * sblocks + sb) * G + threadIdx.x] = make_float2(bm, bs);
    }
}

// Grid: B * Hkv * sblocks blocks of THREADS. STATS: also write the per-block
// (max, sum of exp) records that quest_select can merge (see score_block).
template <bool STATS>
__global__ void __launch_bounds__(THREADS)
quest_score(const half* __restrict__ Q, const half* __restrict__ Kmin, const half* __restrict__ Kmax,
            Params p, int P, int sblocks, float* __restrict__ bounds, float2* __restrict__ stats) {
    score_block<STATS>(Q, Kmin, Kmax, p, P, sblocks, bounds, stats);
}

// Grid: B * Hkv blocks of SEL_THREADS, dynamic shared memory P * 4 bytes.
// Writes the k pages with the largest keys (page_key) of each pair. Requires
// sink + recent <= k <= P. The per-head logsumexp (policy v2) comes either
// from quest_score<true>'s stats (stats != nullptr: warp g merges head g's
// sblocks records) or, without them, from two block reductions over all the
// bounds.
constexpr int SEL_THREADS = 512;

__global__ void __launch_bounds__(SEL_THREADS)
quest_select(const float* __restrict__ bounds, const float2* __restrict__ stats, int sblocks, int P, int k,
             int sink, int recent, int per_head, float scale, int* __restrict__ pages) {
    extern __shared__ uint32_t key[];
    __shared__ float red[SEL_THREADS / 32][G];
    __shared__ float stat[G];
    const int pair = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* bp = bounds + size_t(pair) * G * P;

    auto block_reduce = [&](float (&x)[G], bool is_max) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float y = __shfl_xor_sync(0xffffffffu, x[g], o);
                x[g] = is_max ? fmaxf(x[g], y) : x[g] + y;
            }
            if (lane == 0) red[warp][g] = x[g];
        }
        __syncthreads();
        if (threadIdx.x < G) {
            float r = red[0][threadIdx.x];
            for (int w = 1; w < SEL_THREADS / 32; ++w) r = is_max ? fmaxf(r, red[w][threadIdx.x]) : r + red[w][threadIdx.x];
            stat[threadIdx.x] = r;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) x[g] = stat[g];
        __syncthreads();  // stat / red are reused
    };
    float lse[G] = {};
    if (per_head && stats) {
        if (warp < G) {  // warp g: head g's records, one per score block
            float m = -INFINITY, s = 0.f;
            for (int i = lane; i < sblocks; i += 32) {
                const float2 st = stats[(size_t(pair) * sblocks + i) * G + warp];
                ms_merge(m, s, st.x, st.y);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
                ms_merge(m, s, m2, s2);
            }
            if (lane == 0) stat[warp] = m + __logf(s);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) lse[g] = stat[g];
    } else if (per_head) {
        float mx[G], sm[G];
#pragma unroll
        for (int g = 0; g < G; ++g) mx[g] = -INFINITY, sm[g] = 0.f;
        for (int i = threadIdx.x; i < P; i += SEL_THREADS)
#pragma unroll
            for (int g = 0; g < G; ++g) mx[g] = fmaxf(mx[g], scale * bp[g * P + i]);
        block_reduce(mx, true);
        for (int i = threadIdx.x; i < P; i += SEL_THREADS)
#pragma unroll
            for (int g = 0; g < G; ++g) sm[g] += __expf(scale * bp[g * P + i] - mx[g]);
        block_reduce(sm, false);
#pragma unroll
        for (int g = 0; g < G; ++g) lse[g] = mx[g] + __logf(sm[g]);
    }
    for (int i = threadIdx.x; i < P; i += SEL_THREADS) key[i] = page_key(bp, P, i, lse, sink, recent, per_head, scale);
    radix_topk<SEL_THREADS>(key, P, k, pages + size_t(pair) * k);
}

// ---------------------------------------------------------------- fused

// quest_score<true> + quest_select in one launch. Grid as quest_score, dynamic
// shared memory P * 4 bytes. The last block of a pair to finish (atomic
// counter, as v9_fuse) merges the stats into the logsumexp, builds the keys and
// runs the radix select; the other blocks exit. `counters` [pairs] start at 0
// and are reset by the kernel. Run 10: correct but slower than two kernels (the
// select runs on one 256-thread block, after the slowest score block).
__global__ void __launch_bounds__(THREADS)
quest_fused(const half* __restrict__ Q, const half* __restrict__ Kmin, const half* __restrict__ Kmax, Params p,
            int P, int sblocks, int k, int sink, int recent, int per_head, float* __restrict__ bounds,
            float2* __restrict__ stats, unsigned* __restrict__ counters, int* __restrict__ pages) {
    extern __shared__ uint32_t key[];
    __shared__ float lse[G];
    __shared__ bool last;
    score_block<true>(Q, Kmin, Kmax, p, P, sblocks, bounds, stats);
    const int pair = blockIdx.x / sblocks;

    // the last block of this pair to arrive selects
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(&counters[pair], 1u) == unsigned(sblocks - 1);
        if (last) counters[pair] = 0;  // ready for the next call
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < G) {
        float bm = -INFINITY, bs = 0.f;
        for (int i = 0; i < sblocks; ++i) {
            const float2 st = __ldcg(stats + (size_t(pair) * sblocks + i) * G + threadIdx.x);
            ms_merge(bm, bs, st.x, st.y);
        }
        lse[threadIdx.x] = bm + __logf(bs);
    }
    __syncthreads();
    const float* bp = bounds + size_t(pair) * P * G;
    for (int i = threadIdx.x; i < P; i += THREADS) key[i] = page_key(bp, P, i, lse, sink, recent, per_head, p.scale);
    radix_topk<THREADS>(key, P, k, pages + size_t(pair) * k);
}

}  // namespace attn
