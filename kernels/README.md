# Decode kernels

Two parts: decode **attention** in Metal (Apple M4, below) and the decode
**matmul** in CUDA (NVIDIA T4, [further down](#cuda-decode-matmul-on-t4)).

## Decode attention (Metal)

The hot loop of LLM decoding: one new token per sequence attends to that
sequence's whole KV cache. It does ~1 FLOP per byte, so it is purely
memory-bound: the goal is to stream the KV cache at the GPU's memory bandwidth.

Shape: Qwen3-8B attention (32 query heads, 8 KV heads, head dim 128), fp16
inputs, fp32 accumulation. Every kernel is checked against a CPU reference.

```bash
make kernels-test    # C++ reference self-tests (CPU)
make kernels-bench   # run + verify every Metal kernel, writes results/kernels-metal-M4.md
```

## Files

```
common/attention_ref.hpp   CPU reference: two-pass softmax and online softmax
tests/test_ref.cpp         the two references agree; L=1, huge scores, GQA mapping
metal/attention.metal      GPU kernels v0 to v4 + a bandwidth-ceiling kernel
metal/bench_metal.mm       host: compiles the .metal at runtime, verifies, times
```

No Xcode needed: the host compiles the Metal source at runtime with
`newLibraryWithSource`, and the host itself builds with the command-line clang.

## The optimization ladder (Apple M4, KV cache 134 MB)

| Kernel | Idea | B=8, L=4K | B=1, L=32K | B=32, L=1K |
|---|---|---|---|---|
| `v0_naive` | one thread per (seq, query head) does everything | 6 GB/s | 0.8 GB/s | 24 GB/s |
| `v1_simd` | 256 threads per head: 32 lanes split each 128-dim row (coalesced `half4` loads), 8 simdgroups split the keys | 62 | 86 | 100 |
| `v2_gqa` | one threadgroup per **KV** head: each K/V row is loaded once for its 4 query heads | 96 | 74 | 107 |
| `v3_split` | v2 + split long sequences across threadgroups, then merge the partial softmaxes (flash-decoding) | **104** | **97** | **106** |
| `v4_unroll2/4` | keep 2 or 4 rows loading at once per simdgroup | 102 | 102 | 103 |

Measured streaming-read ceiling: about 100–105 GB/s (spec says 120). Run-to-run
noise is about 5%.

What each step teaches:

1. **v0 → v1, 10–100×: parallelism and coalescing.** v0 runs only B × 32
   threads, and each one reads rows alone. v1 puts 256 threads on each head and
   makes neighbouring lanes read neighbouring bytes.
2. **v1 → v2: don't read the same bytes twice.** With grouped-query attention, 4
   query heads share one KV head. v1 reads each KV row 4 times; v2 reads it once.
3. **v2 loses at B=1: occupancy.** Only 8 threadgroups (one per KV head) for a
   10-core GPU, so most of the chip sits idle. v3 splits the sequence into
   chunks to make enough work, then a small kernel merges the per-chunk
   `(max, sum, acc)` with the same rescaling trick as online softmax.
4. **v3 → v4, no consistent gain: we hit the wall.** v3 already runs at 92–99%
   of the measured ceiling. Unrolling for more memory parallelism can't help
   when the memory is already saturated.

## Where the next speedup comes from

Once you're at the bandwidth ceiling, the only lever left is **moving fewer bytes**:

- **8-bit KV cache** (FP8 on H100 and MI300X, int8 with a per-row scale on M4):
  half the bytes, so roughly 2× faster in this regime. This is what Wafer runs in
  production (`fp8_e4m3` KV).
- **Paged KV cache:** the same kernel, reading through a block table the way
  vLLM's PagedAttention does. It adds indirection but avoids wasted memory.
- **Port to CUDA:** the decode *matmul* is ported first (below); attention next.

## CUDA: decode matmul on T4

Most of a decode step is not attention: it is the linear layers, where each
weight matrix (N outputs × K inputs) multiplies the B tokens of the batch.
Every weight is read once per step and used for only B multiply-adds, so the
step costs weight bytes / bandwidth, **unless the arithmetic per weight gets too
expensive**. That is what happens with 4-bit weights: vLLM's AWQ run on the T4
reached only 53% of peak bandwidth against 68% for fp16, because the GPU must
unpack every 4-bit weight to fp16 before multiplying. These kernels make that
cost visible and remove it.

```bash
make kernels-test          # CPU reference + bit-trick tests (any machine)
make cuda-bench            # on an NVIDIA GPU: verify + time, writes results/kernels-cuda-T4.md
make kaggle-cuda-notebook  # same thing as a Kaggle notebook (notebooks/kaggle_cuda_t4.ipynb)
```

Status: written, compiles in CI (`nvidia/cuda` container, no GPU), **not yet run
on a GPU**. No numbers yet.

### Files

```
common/gemv_ref.hpp      formats (fp16, w4, w8a8), quantizers, CPU reference, Qwen3-4B shapes
tests/test_gemv_ref.cpp  half conversion, the 0x6400 trick, nibble order, quantization error
cuda/gemv_kernels.cuh    the kernels
cuda/bench_gemv.cu       host: build weights, verify vs CPU, time with cold L2, report
```

### The ladder

| Kernel | Idea | What it should teach |
|---|---|---|
| `fp16_v0_naive` | one thread per row | uncoalesced loads: a warp touches 32 rows K×2 bytes apart |
| `fp16_v1_warp` | one warp per row, 16-byte loads, `__ldcs` | coalescing gets close to the ceiling at B=1 |
| `fp16_v2_rows4` | one warp per 4 rows | at B=8, re-reading activations from cache costs more than the weights |
| `w4_v0_simple` | shift, mask, int→float, subtract, multiply per weight | ~5 instructions of unpacking per weight: does a T4 keep up? |
| `w4_v1_fast` | `(w >> 4p) & 0x000F000F \| 0x64006400` → two fp16 `1024+q` in one instruction, then `hsub2`, `hmul2` | ~1.5 instructions per weight, shared by all B tokens, 2-wide half2 math |
| `w4_v2_rows4` | v1 + 4 rows per warp | |
| `w8a8_v0_dp4a` | int8 × int8, `__dp4a` = 4 multiply-adds per instruction | integer math: no unpacking, half the bytes of fp16 |
| `w8a8_v1_rows4` | v0 + 4 rows per warp | |

Two tricks carry the 4-bit kernel:

- **Magic number:** the fp16 number 1024.0 is `0x6400`, and at 1024 the
  mantissa's last bit is worth exactly 1. OR-ing a 4-bit q into the low bits
  gives exactly 1024 + q. Subtracting 1024 + zero is exact, so one multiply by the
  scale finishes the dequant. Tested on the CPU in `test_gemv_ref`.
- **Interleaved nibbles:** weights are packed in order 0,2,4,6,1,3,5,7 inside each
  32-bit word (as AWQ does). The mask `0x000F000F` then lifts weights (2i, 2i+1)
  into the two halves of a `half2`, lined up with a plain `half2` of activations.
  The shuffle is paid once, offline, when the weights are packed.

The bench adds up one full Qwen3-4B decode step (36 layers + `lm_head`) per
format. Comparing that with vLLM's 37.4 ms (fp16) and 15.9 ms (AWQ) per token
splits vLLM's time into matmul and everything else.

### What's not here yet

- **Tensor cores.** T4 has fp16 (65 TFLOPS), int8 (130 TOPS) and int4 (260 TOPS)
  tensor cores. At B ≤ 8 the matmul is memory-bound, so CUDA cores suffice.
  For prefill (hundreds of tokens at once: compute-bound, the TTFT part) the
  int8 path through `mma.sync` is the way to beat fp16 math.
- **W4A8:** 4-bit weights unpacked straight to int8 and multiplied with `dp4a` or
  int8 tensor cores: fewest bytes *and* integer math (the QServe idea).
- **Fusion:** gate and up projections are fused already (one matmul); fusing the
  SiLU activation and the quantization of the next layer's input saves passes.
