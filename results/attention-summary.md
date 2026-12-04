# Decode attention on a Tesla T4: summary

Everything the decode-attention work found, in one place. The step-by-step
reasoning is in [`docs/attention-log.md`](../docs/attention-log.md). The raw tables
are the other `attention-*.md` files in this folder. Graphs are in [`plots/`](plots/),
redrawn from those tables by `make plots`.

## TL;DR

- **Dense attention is near the hardware limit.** v10 reads the fp16 KV cache at
  90-92% of the T4's measured bandwidth (~278 GB/s). With an int8 cache it takes
  about 295 us per layer at every shape we tried.
- **It beats the libraries on the same GPU.** For one decode step over 36 layers
  at 1 x 32K tokens: 10.7 ms (int8) and 19.1 ms (fp16), against 57.7 ms for a
  cuBLAS matmul, 70 ms for PyTorch SDPA and 318 ms for vLLM's Triton kernel.
- **Sparse reads (Quest-style) cut it further on real Qwen3-4B K/V at 16K.**
  Reading 4096 of 16384 tokens: 279 -> 136 us per layer (fp16), with model output
  identical to dense on the needle test. Reading 1024 tokens: 83 us. The answer
  is still found, but the text drifts from dense after 14-18 tokens.
- **The fixed cost now dominates small budgets.** Scoring pages takes ~24 us and
  selecting the top-k ~23 us. Two attempts to shrink it, fusing the kernels and
  passing softmax stats between them, were correct but not faster.
- **TTFT is unchanged.** All of this is decode. Prefill was not touched.
- **Other models:** the full-attention layers of current models (Qwen3, Llama 3,
  Thinking Machines' Inkling family) use GQA with head dim 128, our kernels' design
  point. What they need from us is support for other group sizes (G = 3, 6, 8)
  and, for Inkling, a relative position bias.

## Setup

| | |
|---|---|
| GPU | Tesla T4 on Kaggle (sm_75, 40 SMs, 320 GB/s spec, **~278 GB/s measured**) |
| Model shape | Qwen3-4B: 32 query heads, 8 KV heads (G = 4 query heads per KV head), head dim 128, 36 layers |
| Decode step | one new query per sequence reads that sequence's whole KV cache |
| Random-data shapes | 8 seq x 4K, 1 seq x 32K, 32 seq x 1K tokens (134 MB of fp16 K/V per layer each) |
| Real data | Qwen3-4B K/V from a 16K-token prompt (Python stdlib source with one hidden sentence), layers 0, 9, 18, 27, 35 |
| Checks | every kernel against an exact CPU reference; sparse selection against a CPU top-k |
| Noise | the T4's clock moves under its 70 W cap: repeat runs differ by ~2-5% |

## 1. Dense kernels, v0 to v10

![Kernel by kernel](plots/attention-kernels-T4.png)

| version | idea | 1 x 32K, us | % of ceiling |
|---|---|---|---|
| v0 | one thread per (sequence, query head) | 218,893 | 0% |
| v1 | a warp per row: lanes split the 128 dims | 2,417 | 20% |
| v2 | GQA: read each KV row once for its 4 query heads | 2,947 | 17% |
| v3 | split the sequence across blocks (flash-decoding), merge after | 537 | 91% |
| v4 | 2-4 rows in flight per warp | 546 | 89% |
| v5 | int8 KV cache, one scale per row | 705 | 36% |
| v6 | softmax max updated once per 4-row tile | 717 | 68% |
| v7 | one butterfly sums all 16 dot products of a tile | 549 / 320 int8 | 89% / 78% |
| v8 | int8 -> float by byte permute | 345 int8 | 73% |
| v9 | prefetch the next tile; a fused merge was slower | 539 / 389 int8 | 90% / 65% |
| **v10** | **Q.K on tensor cores (`mma.sync.m16n8k8`)** | **532 / 298 int8** | **91% / 84%** |

int8 rows count int8 bytes, so their "% of ceiling" is against half the data.
v10 at the other shapes: 528 / 295 us (8 x 4K) and 546 / 294 us (32 x 1K).

What mattered most:
1. **Splitting the sequence (v3).** One block per (sequence, KV head) leaves 32 of
   40 SMs idle at 1 user. Splitting fixed that: 2,947 -> 537 us.
2. **Halving the bytes (int8).** Only paid off once the int8 path stopped being
   instruction-bound (v7's butterfly: 705 -> 320 us).
3. **Tensor cores (v10).** Decode is memory-bound, so they help by cutting
   instructions, not math time. P.V stays on CUDA cores.

## 2. Against library attention

![vs libraries](plots/attention-vs-baselines-T4.png)

Same GPU, same shapes, fp16 cache, random K/V (`attention-baselines-T4.md`).
Times are per decode step over 36 layers.

| | 1 x 32K | 8 x 4K | 32 x 1K |
|---|---|---|---|
| PyTorch SDPA (`enable_gqa`) | 70.0 ms | 106.1 ms | 35.4 ms |
| cuBLAS matmul (q.K^T, softmax, P.V) | 57.7 ms | 35.4 ms | 42.8 ms |
| vLLM Triton `unified_attention` | 317.9 ms | 139.8 ms | 112.9 ms |
| **ours, v10 fp16** | **19.1 ms** | **19.0 ms** | **19.6 ms** |
| **ours, v10 int8** | **10.7 ms** | **10.6 ms** | **10.6 ms** |

FlashInfer would not link on Kaggle (`-lcuda`), so it is missing. The vLLM number
is the Triton kernel called on its own: vLLM itself may pick another backend on a T4.

## 3. Real Qwen3-4B K/V

Same kernels on K/V captured from the model (`attention-real-T4.md`):

- **Speed:** v10 fp16 ~293 us per layer at 16K (82% of ceiling). v10 int8
  measured 168-210 us across runs. Part of that spread is clock noise. The
  sparse bench's dense int8 baseline is consistently ~168 us and bench_attention's
  ~205 us; the reason is not yet known.
- **int8 accuracy:** output within 0.016-0.036 of fp16 attention in layers 0-27,
  but 0.47 in layer 35, whose keys have large outlier channels. In the needle
  test (below) an int8 cache still gave text identical to fp16.

## 4. Sparse reads (v11, Quest-style)

How it works, per decode step and per (sequence, KV head):

1. **Score.** Every page of 16 tokens stores the per-dimension min and max of its
   keys. For each query head, `sum_d max(q_d * min_d, q_d * max_d)` is an upper
   bound on that page's q.k. This reads 512 bytes per page instead of 4 KB of K.
2. **Select.** Policy v2 gives each page the max over the 4 heads of
   (bound - that head's logsumexp), always keeps the first page (attention sink)
   and the last 4 (newest tokens), then takes the top-k pages with an 8-bit radix
   select.
3. **Attend.** v10, reading only the selected pages, then the usual merge.

Nothing is evicted. A page skipped now can be picked next step.

![Where the time goes](plots/sparse-step-breakdown-T4.png)

Real K/V, 1 x 16K tokens, us per layer (mean of 5 layers):

| | fp16 | int8 | speedup fp16 / int8 |
|---|---|---|---|
| dense v10 | 279 | 168 | 1x |
| v2, 4096 tokens | 136 | 117 | 2.0x / 1.4x |
| v2, 2048 tokens | 102 | 94 | 2.7x / 1.8x |
| v2, 1024 tokens | 83 | 75 | 3.3x / 2.2x |

On random data at 1 x 32K, where the cache is twice as long, v2 at 1024 tokens is
107 us vs 526 dense (4.9x).

### Accuracy

![Softmax weight kept](plots/sparse-accuracy-T4.png)

"Mass kept" is the share of dense attention's softmax weight inside the selected
pages. The worst query head is what breaks generation, and v2 raised it most.

**Needle test** (`attention-accuracy-T4.md`): a 16K-token prompt with one
hidden passphrase at depth 0.1, 0.5 and 0.9, then a question about it. 24 greedy
tokens are generated with each kernel's approximation simulated in every layer.

| variant | answer found | tokens identical to dense (3 depths) |
|---|---|---|
| dense | 3/3 | 24, 24, 24 |
| int8 cache | 3/3 | 24, 24, 24 |
| 1024 tokens, v1 (raw bound) | **0/3** | 2, 3, 3 |
| 1024, v1 + layers 0-1 dense | 3/3 | 9, 9, 9 |
| 1024, v1 + sink/recent pages | 3/3 | 18, 14, 23 |
| 1024, v1 + per-head ranking | **0/3** | 2, 2, 2 |
| 1024, v2 | 3/3 | 18, 14, 24 |
| 2048, v2 | 3/3 | 18, 14, 24 |
| **4096, v2** | **3/3** | **24, 24, 24** |
| 2048, v2 + int8 cache | 3/3 | 18, 14, 24 |

Keeping the first and last pages is what fixed v1. The question lives in the
last pages, and the first token absorbs a large share of every head's weight.
Caveat: one prompt style, one needle, 24 tokens, simulated in PyTorch. A real
evaluation would be a long-context suite such as RULER or LongBench.

## 5. What did not pay off

![Experiments](plots/sparse-experiments-T4.png)

| attempt | idea | result |
|---|---|---|
| v9 fused merge | last block of each split merges the partial results (no reduce kernel) | 10-50 us slower |
| v11 fused score + select (run 10) | one launch; the last score block of each pair selects | correct, ~20 us slower (61.5 vs 41-47 us) |
| v11 softmax stats (run 11) | score writes per-block (max, sum exp); select merges them | correct, select -3.6 us but score +5.4 us |

The shared lesson: the removed work was small (a launch gap, 128 KB still in
L2), while the change put serial steps on the critical path: a fence, an atomic,
barriers, waiting on the slowest block, and a selection on one 256-thread block.
Small kernels pay for dependent steps, not bytes.

## 6. How much of the GPU each stage uses

Real K/V, 1 x 16K, fp16, v2 at 1024 tokens:

| stage | time | reads | uses | limited by |
|---|---|---|---|---|
| score | 24 us | 4 MB of page min/max | 63% of bandwidth, 320 blocks | memory, plus launch and tail at this size |
| select | 23 us | ~128 KB | **8 of 40 SMs** | latency: one block per (seq, KV head) |
| attend + merge | 36 us | 4 MB of K/V | 42% of bandwidth | memory, plus launch and tail |
| dense v10, for reference | 279 us | 64 MB | 87% of bandwidth | memory |

Unused today: 32 SMs during select, the tensor cores for P.V, and prefill, which
none of this touches.

## 7. What it means for a whole decode step (estimate)

Our kernels have only run in benchmarks, not inside a model, so these are
projections, not measurements. TTFT does not change: it is set by prefill,
which is compute-bound and untouched. Time per output token (TPOT) does. vLLM
measured ~37 ms per token for Qwen3-4B fp16 at short context
([`README.md`](README.md)), almost all of it reading weights. At 1 user x 32K
tokens, attention adds per token:

| attention | added per token (36 layers) | rough TPOT |
|---|---|---|
| cuBLAS matmul baseline | 57.7 ms | ~95 ms |
| v10 int8 | 10.7 ms | ~48 ms |
| v2 sparse, 4096 tokens, int8 | 5.1 ms | ~43 ms |

## 8. Other models and newer architectures

![Attention layouts](plots/model-attention-layouts.png)

From each model's `config.json` on Hugging Face (fetched 2026-12-04):

| model | full layers / total | full layers: q / KV heads (G) | head dim | other layers |
|---|---|---|---|---|
| Qwen3-4B, Qwen3-8B (ours) | 36 / 36 | 32 / 8 (4) | 128 | - |
| Llama 3.1 8B, Mistral 7B | all | 32 / 8 (4) | 128 | - |
| SmolLM3-3B | 36 / 36 | 16 / 4 (4) | 128 | - |
| Llama 3.2 3B, Phi-4-mini | all | 24 / 8 (3) | 128 | - |
| Qwen3-14B | 40 / 40 | 40 / 8 (5) | 128 | - |
| Qwen3-30B-A3B (MoE) | 48 / 48 | 32 / 4 (8) | 128 | - |
| Gemma 3 4B | 5 / 34 | 8 / 4 (2) | 256 | 1024-token window |
| gpt-oss-20b | 12 / 24 | 64 / 8 (8) | 64 | 128-token window, attention sinks |
| Qwen3-Next-80B | 12 / 48 | 16 / 2 (8) | 256 | linear attention (no KV cache) |
| DeepSeek-V3 | MLA | 128 heads share one 576-value latent per token | - | - |

**Thinking Machines Lab's Inkling family**, all released in 2026:

| model | released | params (total / active) | full layers / total | full: q / KV (G) | window layers: q / KV (G), window |
|---|---|---|---|---|---|
| Inkling | Jul 14 | 975B / 41B | 11 / 66 | 64 / 8 (8) | 64 / 16 (4), 512 |
| Inkling-Small | Jul 27 | 276B | 7 / 42 | 32 / 8 (4) | 32 / 8 (4), 512 |
| Inkling-2-Small | Nov 4 | - | 8 / 48 | 48 / 8 (6) | 48 / 8 (6), 1024 |
| Inkling-2-Mini | Nov 17 | 26.4B / 3.4B | 4 / 24 | 24 / 8 (3) | 24 / 8 (3), 1024 |

The whole family shares one layout:
- **Every 6th layer is full attention** (layers 5, 11, 17, ...), and the other
  five read a 512-1024-token window.
- **The full layers always have 8 KV heads and head dim 128.**
- **No RoPE.** A learned relative position bias reaches 1024 tokens back
  (`d_rel` 16, `rel_extent` 1024). Short convolutions run on K and V.
- **Mixture-of-experts** feed-forward layers.
- **Inkling-2-Mini is looped.** Layers 6-17 run 3 times per token
  (`loop_config.num_passes` 3), so 2 of its 4 full layers run 3 times. The config
  does not say whether each pass keeps its own KV cache. `TML-d24-varloop-research`
  is the same network with a variable number of passes.

What this means for these kernels:
- **Where they help.** Long-context decode cost sits in the full-attention layers.
  Window layers read at most 1024 tokens; there is nothing to skip.
- **What already fits.** Every TML model and most dense models use head dim 128.
  Inkling-Small's full and window layers are exactly our shape (G = 4).
- **What's missing.**
  - G is fixed at 4 in the kernels. The butterfly reduction and the tensor-core
    tiles assume it. G = 3, 6 and 8 would cover the Inkling family, Llama 3.2,
    Qwen3-30B-A3B and gpt-oss's full layers.
  - Head dims 64 and 256 (gpt-oss, Gemma 3, Qwen3-Next).
  - An optional distance bias for Inkling-style relative positions, in attend and
    in the page bounds of the newest pages.
- **Out of scope on a T4.**
  - MLA (DeepSeek) and linear attention (Qwen3-Next) need different kernels.
  - Real-K/V tests for any model over ~4B parameters: weights do not fit in 16 GB
    at fp16, and the T4 has no bf16. Those models can be benchmarked as shapes on
    random data.

## 9. Next to published results

[`published-comparison.md`](published-comparison.md): v10 at 79% of spec
bandwidth vs FlashInfer's "close to 100%"; v11 at 4.2x vs Quest's 7.03x at 32K
with a 2048-token budget (same 8x ideal), the gap being select (30 us vs 5-10 us)
and attend.

## 10. Not done yet

- Run the kernels inside a model's decode loop and measure real TPOT (and confirm
  TTFT is unchanged).
- Support G in {2, 3, 5, 6, 8} and head dim 64 / 256; benchmark the Inkling-family
  full-layer shapes at 32K-128K tokens.
- Cut the ~41-47 us fixed cost of score + select: rescore only every few steps and
  reuse the page set, or a two-level top-k that uses more than 8 SMs.
- Measure accuracy on a long-context benchmark suite, not one needle.
- Explain the 168 vs ~205 us gap between the two benches' int8 dense timings.

## Reproduce

```bash
make kernels-test                                   # CPU references, incl. sparse selection (no GPU)
python notebooks/build_kaggle_cuda.py sparse real   # Kaggle notebook: benches + real K/V + needle test
make plots                                          # redraw results/plots/*.png from these tables
```

Sources for the model configs: [Qwen](https://huggingface.co/Qwen),
[Thinking Machines](https://huggingface.co/thinkingmachines),
[Inkling 2 Mini announcement](https://thinkingmachines.ai/news/inkling-2-mini/),
[Inkling model card](https://thinkingmachines.ai/model-card/inkling/).
