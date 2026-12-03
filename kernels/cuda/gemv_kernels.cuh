// Decode matmul kernels for NVIDIA T4 (sm_75): y[b][n] = sum_k W[n][k] * x[b][k].
//
// Three weight formats (see kernels/common/gemv_ref.hpp), each as a ladder of
// versions that change one thing at a time:
//
//   fp16   v0 naive        one thread per output row
//          v1 warp         one warp per row, 16-byte coalesced loads
//          v2 rows4        one warp per 4 rows: activations reused from registers
//   w4     v0 simple       unpack each 4-bit weight with shift/mask/int->float
//          v1 fast         "magic number" unpack: 2 weights per ~3 half2 instructions
//          v2 rows4        v1 + 4 rows per warp
//   w8a8   v0 dp4a         int8 x int8, 4 multiply-adds per __dp4a instruction
//          v1 rows4        v0 + 4 rows per warp
//   fp16 / w4  v3 mma      tensor cores do the multiply-adds (fixes batches > 1)
//              v4 mma_wide v3 with 2x (fp16) / 4x (w4) longer contiguous reads per row
//
// Every kernel: 128 threads per block = 4 warps; each warp owns R rows; the
// lanes of a warp split K, then add their partial sums with warp shuffles.
// Outputs are float so the host can check them precisely.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>

namespace gemv {

constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS = 32 * WARPS_PER_BLOCK;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int warp_sum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ half2 as_half2(uint32_t u) {
    half2 h;
    memcpy(&h, &u, 4);
    return h;
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;  // j is a constant after unrolling
}

// ---------------------------------------------------------------- ceiling
// Streams a big buffer with 16-byte loads: the most bandwidth any kernel here can get.
__global__ void bw_read(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t acc = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;  // practically never true; keeps the loads alive
}

// ---------------------------------------------------------------- fp16
// v0: thread n computes row n. At step k, the 32 threads of a warp read 32
// addresses K*2 bytes apart: 32 separate memory transactions for 64 useful bytes.
template <int B>
__global__ void __launch_bounds__(THREADS)
fp16_naive(const half* __restrict__ W, const half* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc[B] = {};
    const half* w = W + size_t(n) * K;
    for (int k = 0; k < K; ++k) {
        const float wk = __half2float(w[k]);
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] += wk * __half2float(x[size_t(b) * K + k]);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) y[size_t(b) * N + n] = acc[b];
}

// v1 (R=1) / v2 (R=4): a warp reads 32 consecutive 16-byte chunks of a row
// (512 contiguous bytes per load instruction). __ldcs marks weights "read once"
// so they don't push the activations out of cache. With R rows per warp, each
// activation chunk loaded into registers is used R times.
template <int B, int R>
__global__ void __launch_bounds__(THREADS)
fp16_warp(const half* __restrict__ W, const half* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;  // whole warp leaves together
    float acc[R][B] = {};
    const int K8 = K / 8;
    for (int i = lane; i < K8; i += 32) {
        uint4 xv[B];
#pragma unroll
        for (int b = 0; b < B; ++b) xv[b] = reinterpret_cast<const uint4*>(x + size_t(b) * K)[i];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= N) continue;
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(W + size_t(row0 + r) * K) + i);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(as_half2(word_of(wv, j)));
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const float2 xf = __half22float2(as_half2(word_of(xv[b], j)));
                    acc[r][b] += wf.x * xf.x + wf.y * xf.y;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float s = warp_sum(acc[r][b]);
            if (lane == 0 && row0 + r < N) y[size_t(b) * N + row0 + r] = s;
        }
}

// ---------------------------------------------------------------- w4 (W4A16)
// Layout per row: K/8 uint32 words, nibble order {0,2,4,6,1,3,5,7} (W4_ORDER);
// per 128-weight group a half scale and a uint8 zero. Each lane takes 32
// weights (one uint4 = 4 words) at a time, so a group spans 4 neighbouring lanes.
//
// FAST = false: each weight costs shift, and, int->float, subtract, multiply
//   (~5 instructions) before its multiply-add.
// FAST = true: (word >> 4p) & 0x000F000F | 0x64006400 builds two fp16 numbers
//   1024+q_a and 1024+q_b in ONE instruction (the compiler emits a single LOP3).
//   Subtracting half2(1024+z) is exact; one hmul2 applies the scale. That is
//   ~3 instructions per 2 weights, done once and shared by all B tokens, and the
//   dot product runs on half2 (2 multiply-adds per instruction).
template <int B, int R, bool FAST>
__global__ void __launch_bounds__(THREADS)
w4_gemv(const uint32_t* __restrict__ qw, const half* __restrict__ scales,
        const uint8_t* __restrict__ zeros, const half* __restrict__ x, float* __restrict__ y,
        int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const int KC = K / 32;   // 32-weight chunks per row
    const int G = K / 128;   // groups per row
    float acc[R][B] = {};
    for (int c = lane; c < KC; c += 32) {
        const int g = c >> 2;
        uint4 wq[R];
        half2 s2[R], z2[R];
        float sf[R], zf[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = row0 + r < N ? row0 + r : row0;  // out-of-range rows: compute, don't store
            wq[r] = __ldcs(reinterpret_cast<const uint4*>(qw + size_t(n) * (K / 8)) + c);
            const half s = scales[size_t(n) * G + g];
            const int z = zeros[size_t(n) * G + g];
            s2[r] = __half2half2(s);
            z2[r] = __half2half2(__int2half_rn(1024 + z));
            sf[r] = __half2float(s);
            zf[r] = float(z);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // word j holds weights k = 32c + 8j .. +7
            uint4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b)
                xv[b] = reinterpret_cast<const uint4*>(x + size_t(b) * K)[4 * c + j];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t word = word_of(wq[r], j);
                if (FAST) {
                    half2 w2[4];  // w2[p] = weights (2p, 2p+1) of this word
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t u = ((word >> (4 * p)) & 0x000F000Fu) | 0x64006400u;
                        w2[p] = __hmul2(__hsub2(as_half2(u), z2[r]), s2[r]);
                    }
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        half2 a = __hmul2(w2[0], as_half2(xv[b].x));
                        a = __hfma2(w2[1], as_half2(xv[b].y), a);
                        a = __hfma2(w2[2], as_half2(xv[b].z), a);
                        a = __hfma2(w2[3], as_half2(xv[b].w), a);
                        const float2 f = __half22float2(a);  // 8 products in half, then float
                        acc[r][b] += f.x + f.y;
                    }
                } else {
                    float wf[8];
#pragma unroll
                    for (int pos = 0; pos < 8; ++pos) {
                        const int k = pos < 4 ? 2 * pos : 2 * (pos - 4) + 1;  // W4_ORDER
                        wf[k] = (float((word >> (4 * pos)) & 0xfu) - zf[r]) * sf[r];
                    }
#pragma unroll
                    for (int b = 0; b < B; ++b)
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const float2 xf = __half22float2(as_half2(word_of(xv[b], m)));
                            acc[r][b] += wf[2 * m] * xf.x + wf[2 * m + 1] * xf.y;
                        }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float s = warp_sum(acc[r][b]);
            if (lane == 0 && row0 + r < N) y[size_t(b) * N + row0 + r] = s;
        }
}

// ---------------------------------------------------------------- w8a8
// int8 weights (scale per row) x int8 activations (scale per token). __dp4a
// does 4 int8 multiply-adds into an int32 in one instruction; the two scales
// are applied once at the end. T4's int8 tensor cores (130 TOPS, 2x fp16) are
// the next step for larger batches; at decode batch sizes dp4a is enough to
// stay memory-bound, and int8 weights are half the bytes of fp16.
template <int B, int R>
__global__ void __launch_bounds__(THREADS)
w8a8_dp4a(const int8_t* __restrict__ W, const float* __restrict__ wscale,
          const int8_t* __restrict__ xq, const float* __restrict__ xscale, float* __restrict__ y,
          int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    int acc[R][B] = {};
    const int K16 = K / 16;
    for (int i = lane; i < K16; i += 32) {
        int4 xv[B];
#pragma unroll
        for (int b = 0; b < B; ++b) xv[b] = reinterpret_cast<const int4*>(xq + size_t(b) * K)[i];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= N) continue;
            const int4 wv = __ldcs(reinterpret_cast<const int4*>(W + size_t(row0 + r) * K) + i);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                int a = acc[r][b];
                a = __dp4a(wv.x, xv[b].x, a);
                a = __dp4a(wv.y, xv[b].y, a);
                a = __dp4a(wv.z, xv[b].z, a);
                a = __dp4a(wv.w, xv[b].w, a);
                acc[r][b] = a;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int s = warp_sum(acc[r][b]);
            if (lane == 0 && row0 + r < N)
                y[size_t(b) * N + row0 + r] = float(s) * wscale[row0 + r] * xscale[b];
        }
}

// ---------------------------------------------------------------- tensor cores
// v3: hand the multiply-adds to the tensor cores. One mma.sync.m16n8k8 (sm_75)
// multiplies a 16x8 tile of W (16 rows, 8 k) by an 8x8 tile of x (8 k, 8
// tokens) into a 16x8 tile of y: 1024 multiply-adds in one warp instruction.
// Batches smaller than 8 pad the token side with zeros; that wasted math is
// free because the kernel waits on memory anyway.
//
// Fragment layout (PTX ISA, m16n8k8 .f16): lane = 4*g + t (g = 0..7, t = 0..3)
//   A: a0 = W[row g][k 2t, 2t+1], a1 = W[row g+8][k 2t, 2t+1]
//   B: b0 = x[k 2t, 2t+1][token g]
//   C: c0,c1 = y[row g][token 2t, 2t+1], c2,c3 = y[row g+8][token 2t, 2t+1]
// The 8 k values of one mma may be any 8 columns, as long as A and B agree.
// So each thread loads 8 *consecutive* k (one 16-byte load, coalesced across
// t) and feeds pair p of them to mma step p: step p covers k = 8t + 2p, +1.
//
// Each block owns 16*MT rows; its 4 warps split K and add their partial tiles
// through shared memory at the end (split-K), which keeps enough blocks in
// flight for the short 2560-row matrices.
__device__ __forceinline__ void mma_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t as_u32(half2 h) {
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// Sum the 4 warps' C fragments and store tokens < B.
template <int B, int MT>
__device__ __forceinline__ void splitk_store(const float (&c)[MT][4], float* __restrict__ y,
                                             int N, int row_base) {
    __shared__ float red[WARPS_PER_BLOCK][MT][4][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][m][i][lane] = c[m][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) s += red[w][m][i][lane];
            const int row = row_base + 16 * m + g + (i >= 2 ? 8 : 0);
            const int tok = 2 * t + (i & 1);
            if (row < N && tok < B) y[size_t(tok) * N + row] = s;
        }
}

// V = 16-byte loads per thread per row per step (1: 32 k per step, 2: 64 k).
template <int B, int MT, int V>
__global__ void __launch_bounds__(THREADS)
fp16_mma(const half* __restrict__ W, const half* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int row_base = blockIdx.x * 16 * MT;
    float c[MT][4] = {};
    const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll 2
    for (int kc = warp; kc < K / (32 * V); kc += WARPS_PER_BLOCK) {
        const size_t k0 = size_t(kc) * 32 * V + 8 * V * t;  // this thread's 8V consecutive k
        uint4 xv[V], lo[MT][V], hi[MT][V];
#pragma unroll
        for (int v = 0; v < V; ++v)
            xv[v] = g < B ? *reinterpret_cast<const uint4*>(x + size_t(g) * K + k0 + 8 * v) : zero;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r0 = row_base + 16 * m + g, r1 = r0 + 8;
#pragma unroll
            for (int v = 0; v < V; ++v) {
                lo[m][v] = r0 < N ? __ldcs(reinterpret_cast<const uint4*>(W + size_t(r0) * K + k0) + v) : zero;
                hi[m][v] = r1 < N ? __ldcs(reinterpret_cast<const uint4*>(W + size_t(r1) * K + k0) + v) : zero;
            }
        }
#pragma unroll
        for (int v = 0; v < V; ++v)
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    mma_m16n8k8(c[m], word_of(lo[m][v], p), word_of(hi[m][v], p), word_of(xv[v], p));
    }
    splitk_store<B, MT>(c, y, N, row_base);
}

// 4-bit weights into tensor cores. Each thread loads WPT words (8*WPT weights)
// per row per step: WPT = 2 -> the 4 threads of a row read 32 contiguous bytes;
// WPT = 4 -> 64 bytes, and a step covers exactly one 128-weight quantization
// group. It unpacks them with the magic-number trick into exactly the half2
// pairs its A fragment needs, and the tensor core does all B tokens at once.
template <int WPT>
__device__ __forceinline__ void load_words(const uint32_t* p, uint32_t (&w)[WPT]) {
    if constexpr (WPT == 4) {
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
        const uint2 v = __ldcs(reinterpret_cast<const uint2*>(p));
        w[0] = v.x; w[1] = v.y;
    }
}

template <int B, int MT, int WPT>
__global__ void __launch_bounds__(THREADS)
w4_mma(const uint32_t* __restrict__ qw, const half* __restrict__ scales,
       const uint8_t* __restrict__ zeros, const half* __restrict__ x, float* __restrict__ y,
       int N, int K) {
    static_assert(WPT == 2 || WPT == 4, "2 or 4 words per thread");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int row_base = blockIdx.x * 16 * MT;
    const int G = K / 128;
    float c[MT][4] = {};
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
#pragma unroll 2
    for (int kc = warp; kc < K / (32 * WPT); kc += WARPS_PER_BLOCK) {
        const size_t kstep = size_t(kc) * 32 * WPT;
        const size_t k0 = kstep + 8 * WPT * t;  // this thread's 8*WPT consecutive k
        const int grp = int(kstep / 128);       // a step never crosses a group boundary
        uint4 xv[WPT];
#pragma unroll
        for (int w = 0; w < WPT; ++w)
            xv[w] = g < B ? *reinterpret_cast<const uint4*>(x + size_t(g) * K + k0 + 8 * w) : zero4;
        uint32_t wq[MT][2][WPT];
        half2 s2[MT][2], z2[MT][2];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // h = 0: row g, h = 1: row g + 8
                const int r = row_base + 16 * m + g + 8 * h;
                const int rr = r < N ? r : 0;  // out-of-range rows: read row 0, never stored
                load_words<WPT>(qw + size_t(rr) * (K / 8) + k0 / 8, wq[m][h]);
                const size_t gi = size_t(rr) * G + grp;
                s2[m][h] = __half2half2(scales[gi]);
                z2[m][h] = __half2half2(__int2half_rn(1024 + zeros[gi]));
            }
#pragma unroll
        for (int w = 0; w < WPT; ++w)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t b0 = word_of(xv[w], p);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    uint32_t a[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t u = ((wq[m][h][w] >> (4 * p)) & 0x000F000Fu) | 0x64006400u;
                        a[h] = as_u32(__hmul2(__hsub2(as_half2(u), z2[m][h]), s2[m][h]));
                    }
                    mma_m16n8k8(c[m], a[0], a[1], b0);
                }
            }
    }
    splitk_store<B, MT>(c, y, N, row_base);
}

// Per-token symmetric int8 quantization of the activations (one block per
// token). W8A8 pays this before every matmul; the bench times it separately.
__global__ void __launch_bounds__(256)
quantize_act8(const half* __restrict__ x, int K, int8_t* __restrict__ q, float* __restrict__ scales) {
    __shared__ float part[32];
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const half* xb = x + size_t(b) * K;
    float amax = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(__half2float(xb[k])));
    amax = warp_max(amax);
    if (lane == 0) part[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = lane < int(blockDim.x >> 5) ? part[lane] : 0.f;
        amax = warp_max(amax);
        if (lane == 0) part[0] = amax;
    }
    __syncthreads();
    const float s = part[0] > 0.f ? part[0] / 127.f : 1.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int v = __float2int_rn(__half2float(xb[k]) / s);
        q[size_t(b) * K + k] = int8_t(max(-127, min(127, v)));
    }
    if (threadIdx.x == 0) scales[b] = s;
}

}  // namespace gemv
