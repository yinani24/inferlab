# Decode attention kernels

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
- **Port to CUDA:** the same ladder on an H100 over Modal, with warps instead
  of simdgroups, so the M4 and H100 numbers can be compared.
