// Decode attention kernels for Apple GPUs, from naive to optimized.
// Layouts and math: see kernels/common/attention_ref.hpp.
//
//   v0_naive  one thread per (seq, q-head), walks the whole cache alone
//   v1_simd   one threadgroup per (seq, q-head); 32 lanes split a 128-dim row,
//             8 simdgroups split the keys; coalesced half4 loads
//   v2_gqa    one threadgroup per (seq, KV-head): each K/V row is loaded once
//             and used by all G query heads that share it (GQA)
//   v3_split  v2 + split the sequence across threadgroups (flash-decoding),
//             then a small reduce kernel merges the partial softmaxes
//   v4_unroll v3 + each simdgroup keeps U rows of K and V loading at once
//             (more memory requests in flight hides DRAM latency)
//   bw_read   not attention: pure streaming read, the achievable-bandwidth ceiling
//
// Every kernel uses the same online-softmax update:
//   m' = max(m, s);  c = exp(m - m');  e = exp(s - m');  l = l*c + e;  acc = acc*c + e*v
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D = 128;        // head dim, fixed so each lane's slice lives in registers
constant constexpr uint G = 4;          // query heads per KV head (Qwen3-8B: 32 / 8)
constant constexpr uint NSG = 8;        // simdgroups per threadgroup
constant constexpr uint ROW4 = D / 4;   // half4 per row = 32 = one per lane
constant constexpr float NEG_BIG = -1e30f;  // finite "-inf": safe under fast math

struct Params {
    uint B, Hq, Hkv, L;
    float scale;
    uint chunk;   // v3: keys per split
    uint splits;  // v3: splits per (seq, KV head)
    uint pad;
};

// ---------------------------------------------------------------- v0
kernel void attn_v0_naive(device const half* Q [[buffer(0)]],
                          device const half* K [[buffer(1)]],
                          device const half* V [[buffer(2)]],
                          device half* O [[buffer(3)]],
                          constant Params& p [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= p.B * p.Hq) return;
    const uint b = gid / p.Hq, h = gid % p.Hq, kvh = h / (p.Hq / p.Hkv);
    device const half* q = Q + ulong(gid) * D;
    const ulong base = (ulong(b) * p.Hkv + kvh) * p.L * D;
    device const half* k = K + base;
    device const half* v = V + base;

    float acc[D];
    for (uint d = 0; d < D; ++d) acc[d] = 0;
    float m = NEG_BIG, l = 0;
    for (uint t = 0; t < p.L; ++t) {
        float s = 0;
        for (uint d = 0; d < D; ++d) s += float(q[d]) * float(k[ulong(t) * D + d]);
        s *= p.scale;
        const float mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e;
        for (uint d = 0; d < D; ++d) acc[d] = acc[d] * c + e * float(v[ulong(t) * D + d]);
        m = mn;
    }
    for (uint d = 0; d < D; ++d) O[ulong(gid) * D + d] = half(acc[d] / l);
}

// ---------------------------------------------------------------- v1
kernel void attn_v1_simd(device const half* Q [[buffer(0)]],
                         device const half* K [[buffer(1)]],
                         device const half* V [[buffer(2)]],
                         device half* O [[buffer(3)]],
                         constant Params& p [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg / p.Hq, h = tg % p.Hq, kvh = h / (p.Hq / p.Hkv);
    const float4 q = float4(((device const half4*)(Q + ulong(tg) * D))[lane]) * p.scale;
    const ulong base4 = (ulong(b) * p.Hkv + kvh) * p.L * ROW4;
    device const half4* k = (device const half4*)K + base4;
    device const half4* v = (device const half4*)V + base4;

    float m = NEG_BIG, l = 0;
    float4 acc = 0;
    for (uint t = sg; t < p.L; t += NSG) {
        const float s = simd_sum(dot(q, float4(k[ulong(t) * ROW4 + lane])));
        const float mn = max(m, s), c = exp(m - mn), e = exp(s - mn);
        l = l * c + e;
        acc = acc * c + e * float4(v[ulong(t) * ROW4 + lane]);
        m = mn;
    }

    threadgroup float tm[NSG], tl[NSG];
    threadgroup float4 tacc[NSG][ROW4];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    tacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = NEG_BIG;
        for (uint i = 0; i < NSG; ++i) M = max(M, tm[i]);
        float Lsum = 0;
        float4 A = 0;
        for (uint i = 0; i < NSG; ++i) {
            const float w = exp(tm[i] - M);
            Lsum += tl[i] * w;
            A += tacc[i][lane] * w;
        }
        ((device half4*)(O + ulong(tg) * D))[lane] = half4(A / Lsum);
    }
}

// ---------------------------------------------------------------- v2 / v3 shared core
// Processes keys [t_begin, t_end) for the G query heads of one KV head and
// leaves the merged (max, sum, unnormalised acc) per head in threadgroup memory.
struct GqaState { float m[G]; float l[G]; float4 acc[G]; };

static inline void online_update(thread GqaState& st, thread const float4 (&q)[G],
                                 float4 kk, float4 vv) {
    for (uint g = 0; g < G; ++g) {
        const float s = simd_sum(dot(q[g], kk));
        const float mn = max(st.m[g], s), c = exp(st.m[g] - mn), e = exp(s - mn);
        st.l[g] = st.l[g] * c + e;
        st.acc[g] = st.acc[g] * c + e * vv;
        st.m[g] = mn;
    }
}

template <uint U>
static inline void gqa_scan(device const half* Q, device const half4* k, device const half4* v,
                            constant Params& p, uint b, uint kvh, uint t_begin, uint t_end,
                            uint sg, uint lane,
                            threadgroup float (&tm)[NSG][G], threadgroup float (&tl)[NSG][G],
                            threadgroup float4 (&tacc)[NSG][G][ROW4]) {
    device const half4* qp = (device const half4*)(Q + (ulong(b) * p.Hq + kvh * G) * D);
    float4 q[G];
    for (uint g = 0; g < G; ++g) q[g] = float4(qp[g * ROW4 + lane]) * p.scale;

    GqaState st;
    for (uint g = 0; g < G; ++g) { st.m[g] = NEG_BIG; st.l[g] = 0; st.acc[g] = 0; }

    uint t = t_begin + sg;
    // main loop: issue all U loads first, then do the math
    for (; t + (U - 1) * NSG < t_end; t += U * NSG) {
        float4 kk[U], vv[U];
        for (uint u = 0; u < U; ++u) {
            kk[u] = float4(k[ulong(t + u * NSG) * ROW4 + lane]);
            vv[u] = float4(v[ulong(t + u * NSG) * ROW4 + lane]);
        }
        for (uint u = 0; u < U; ++u) online_update(st, q, kk[u], vv[u]);
    }
    for (; t < t_end; t += NSG)  // tail
        online_update(st, q, float4(k[ulong(t) * ROW4 + lane]), float4(v[ulong(t) * ROW4 + lane]));
    for (uint g = 0; g < G; ++g) {
        if (lane == 0) { tm[sg][g] = st.m[g]; tl[sg][g] = st.l[g]; }
        tacc[sg][g][lane] = st.acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Simdgroup g (< G) merges the NSG partial states of query head g.
static inline void gqa_merge(uint g, uint lane, threadgroup float (&tm)[NSG][G],
                             threadgroup float (&tl)[NSG][G],
                             threadgroup float4 (&tacc)[NSG][G][ROW4],
                             thread float& M, thread float& Lsum, thread float4& A) {
    M = NEG_BIG;
    for (uint i = 0; i < NSG; ++i) M = max(M, tm[i][g]);
    Lsum = 0;
    A = 0;
    for (uint i = 0; i < NSG; ++i) {
        const float w = exp(tm[i][g] - M);
        Lsum += tl[i][g] * w;
        A += tacc[i][g][lane] * w;
    }
}

// ---------------------------------------------------------------- v2
kernel void attn_v2_gqa(device const half* Q [[buffer(0)]],
                        device const half* K [[buffer(1)]],
                        device const half* V [[buffer(2)]],
                        device half* O [[buffer(3)]],
                        constant Params& p [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg / p.Hkv, kvh = tg % p.Hkv;
    const ulong base4 = (ulong(b) * p.Hkv + kvh) * p.L * ROW4;
    threadgroup float tm[NSG][G], tl[NSG][G];
    threadgroup float4 tacc[NSG][G][ROW4];
    gqa_scan<1>(Q, (device const half4*)K + base4, (device const half4*)V + base4, p, b, kvh,
                0, p.L, sg, lane, tm, tl, tacc);
    if (sg < G) {
        float M, Lsum;
        float4 A;
        gqa_merge(sg, lane, tm, tl, tacc, M, Lsum, A);
        const ulong h = ulong(b) * p.Hq + kvh * G + sg;
        ((device half4*)(O + h * D))[lane] = half4(A / Lsum);
    }
}

// ---------------------------------------------------------------- v3
// Grid: B * Hkv * splits threadgroups. Writes per-(head, split) partials:
//   Pm, Pl [B*Hq][splits]      running max and sum
//   Pacc   [B*Hq][splits][D]   unnormalised weighted sum of V
template <uint U>
static inline void split_body(device const half* Q, device const half* K, device const half* V,
                              constant Params& p, device float* Pm, device float* Pl,
                              device float4* Pacc, uint tg, uint sg, uint lane,
                              threadgroup float (&tm)[NSG][G], threadgroup float (&tl)[NSG][G],
                              threadgroup float4 (&tacc)[NSG][G][ROW4]) {
    const uint split = tg % p.splits, pair = tg / p.splits;
    const uint b = pair / p.Hkv, kvh = pair % p.Hkv;
    const uint t0 = split * p.chunk, t1 = min(p.L, t0 + p.chunk);
    const ulong base4 = (ulong(b) * p.Hkv + kvh) * p.L * ROW4;
    gqa_scan<U>(Q, (device const half4*)K + base4, (device const half4*)V + base4, p, b, kvh,
                t0, t1, sg, lane, tm, tl, tacc);
    if (sg < G) {
        float M, Lsum;
        float4 A;
        gqa_merge(sg, lane, tm, tl, tacc, M, Lsum, A);
        const ulong slot = (ulong(b) * p.Hq + kvh * G + sg) * p.splits + split;
        if (lane == 0) { Pm[slot] = M; Pl[slot] = Lsum; }
        Pacc[slot * ROW4 + lane] = A;
    }
}

#define SPLIT_KERNEL(NAME, U)                                                           \
    kernel void NAME(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], \
                     device const half* V [[buffer(2)]], constant Params& p [[buffer(4)]],   \
                     device float* Pm [[buffer(5)]], device float* Pl [[buffer(6)]],         \
                     device float4* Pacc [[buffer(7)]],                                      \
                     uint tg [[threadgroup_position_in_grid]],                               \
                     uint sg [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                              \
        threadgroup float tm[NSG][G], tl[NSG][G];                                            \
        threadgroup float4 tacc[NSG][G][ROW4];                                               \
        split_body<U>(Q, K, V, p, Pm, Pl, Pacc, tg, sg, lane, tm, tl, tacc);                 \
    }

// Grid: B * Hkv * splits threadgroups. Writes per-(head, split) partials:
//   Pm, Pl [B*Hq][splits]      running max and sum
//   Pacc   [B*Hq][splits][D]   unnormalised weighted sum of V
SPLIT_KERNEL(attn_v3_split, 1)
SPLIT_KERNEL(attn_v4_unroll2, 2)
SPLIT_KERNEL(attn_v4_unroll4, 4)

// Grid: B * Hq threadgroups of 32 threads. Merges the splits of one query head.
kernel void attn_v3_reduce(device half* O [[buffer(3)]],
                           constant Params& p [[buffer(4)]],
                           device const float* Pm [[buffer(5)]],
                           device const float* Pl [[buffer(6)]],
                           device const float4* Pacc [[buffer(7)]],
                           uint h [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const ulong first = ulong(h) * p.splits;
    float M = NEG_BIG;
    for (uint s = 0; s < p.splits; ++s) M = max(M, Pm[first + s]);
    float Lsum = 0;
    float4 A = 0;
    for (uint s = 0; s < p.splits; ++s) {
        const float w = exp(Pm[first + s] - M);
        Lsum += Pl[first + s] * w;
        A += Pacc[(first + s) * ROW4 + lane] * w;
    }
    ((device half4*)(O + ulong(h) * D))[lane] = half4(A / Lsum);
}

// ---------------------------------------------------------------- bandwidth ceiling
// Every thread streams float4s with a grid-wide stride; one partial sum per
// thread is written so the compiler cannot drop the loads.
kernel void bw_read(device const float4* X [[buffer(0)]],
                    device float* out [[buffer(1)]],
                    constant uint& n4 [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint grid [[threads_per_grid]]) {
    float4 acc = 0;
    for (uint i = gid; i < n4; i += grid) acc += X[i];
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}
