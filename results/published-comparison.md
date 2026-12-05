# Our results next to published ones

How each optimization here relates to a published technique, and how close we
get to the published numbers. Published numbers come from different GPUs and
models, so each comparison is normalized to its own ideal (bytes saved, or the
bandwidth floor) before it is compared. Where that is not possible, the row says
so. Ours are quoted from the result files in this folder. Published numbers were
read from the sources at the bottom on 2026-12-04.

![Ours vs published, each against its own ideal](plots/published-comparison.png)

## TL;DR

| comparison | ours | published | verdict |
|---|---|---|---|
| Dense decode attention, % of spec bandwidth | 79% (91% of measured), T4, 1 x 32K | FlashInfer: "close to 100%" for long single-request decode (no figure given) | close; we can't run FlashInfer on Kaggle to check |
| Flash-decoding split, 1 x 32K | 2,947 -> 537 us (5.5x) | Flash-Decoding: attention up to 50x faster than FlashAttention at long context, time ~flat up to 32K | same idea, same effect: ours is also flat (528-546 us across shapes) |
| Sparse attention, 32K, 2048-token budget | 4.2x (52% of the 8x ideal) | Quest: 7.03x (88% of ideal), RTX 4090 | **behind**: our select is 30 us vs Quest's 5-10 us top-k, and our attend runs at ~60% |
| Sparse accuracy | needle at 16K found with 1024 tokens; output identical to dense with 4096 | Quest: passkey 99% at 10K with 64+ tokens; 96-100% at 100K with 1024+ | similar trend, different tests: ours is one needle on Qwen3-4B |
| 4-bit weight matmul vs fp16 | 2.5x of a 3.0x ideal (85%), 8 users | Marlin: ~3.9x of 3.87x (~100%), batch up to 16-32, A10 | **behind**: short-K layers (`qkv_proj`) sit at ~55% of floor |
| Serving decode, 1 user, % of bandwidth floor | T4 vLLM fp16 68%, AWQ 53%; M4 MLX 65-71% | L4 81%, L40S 72%, A100 31%, H100 27% (Qwen2.5-7B, ctx 2048) | in the same band as the small GPUs |

## How we optimized, and the published idea behind each step

| step | what changed | effect on the T4 | published counterpart |
|---|---|---|---|
| v1-v2 | a warp per row (v1); each KV row read once for its 4 query heads (v2, GQA) | 218,893 -> 2,417 us (v1); v2 pays off only once split (v3) | GQA ([Ainslie et al.](https://arxiv.org/abs/2305.13245)); FlashInfer's GQA decode |
| v3 | split the sequence across blocks, merge partial softmaxes | 2,947 -> 537 us | [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) |
| v5-v8 | int8 KV cache, one scale per row; cheap int8 -> float | 298 us per layer (int8) vs 532 (fp16) | KV-cache quantization (as vLLM's FP8 KV cache option) |
| v10 | Q.K on tensor cores (`mma.sync`), P.V on CUDA cores | fewer instructions, 91% of measured bandwidth | FlashInfer: tensor cores for GQA decode |
| v11 | page min/max bounds -> top-k pages -> attend only those | 4.2-4.9x at 32K (random), 2.0-3.3x at 16K (real K/V) | [Quest](https://arxiv.org/abs/2406.10774) |
| matmul | 4-bit weights unpacked in registers, tensor cores do the math | 34.2 -> 13.7 ms of matmuls per step at 8 users | [Marlin](https://github.com/IST-DASLab/marlin) |

Full ladders: [`attention-summary.md`](attention-summary.md) and
[`../kernels/README.md`](../kernels/README.md).

## 1. Dense decode attention

| | GPU | setup | number |
|---|---|---|---|
| **ours, v10 fp16** | T4 (320 GB/s spec, ~278 measured) | Qwen3-4B shape, 1 x 32K | 532 us per layer, 252 GB/s = **79% of spec, 91% of measured** |
| **ours, v10 int8** | T4 | same | 298 us per layer |
| FlashInfer | A100, H100, RTX 4090, RTX 6000 Ada | metric: bytes / latency / spec bandwidth, cold cache | "close to 100%" for long single-request decode; GQA decode on CUDA cores "40%+"; tensor cores 3x faster than vLLM at batch 64 |
| Flash-Decoding | A100, f16, batch 1 | 16 query / 2 KV heads, head dim 128 | attention time ~constant up to 32K; up to 8x faster end to end |

Same metric as FlashInfer (bytes / latency / spec bandwidth), so 79% sits
against their "close to 100%". The T4's measured ceiling is ~87% of spec, which
is why "of measured" reads higher. FlashInfer would not link on Kaggle, so we
have no same-GPU number for it ([`attention-summary.md`](attention-summary.md),
section 2).

## 2. Sparse attention vs Quest

Both read per-page key bounds, pick the top-k pages, and attend only to those.
Quest's kernel numbers are on an RTX 4090 with Llama2-7B (32 heads, no GQA).
Ours are on a T4 with Qwen3-4B's shape (8 KV heads, 4 query heads each). Both
use 16-token pages.

**The ideal is the same for both: 8x.** Dense reads K and V for all 32,768
tokens. Sparse reads the page bounds (min and max per page: 1/16 of the K+V
bytes) plus K and V for 2,048 tokens (another 1/16). 2/16 of the bytes = 8x.

| at 32K, budget 2048 | ours (T4, fp16) | Quest (RTX 4090) |
|---|---|---|
| speedup over dense | **4.2x** (526 -> 126 us) | **7.03x** |
| % of the 8x ideal | 52% | 88% |
| top-k / select | 30.1 us | 5-10 us (RAFT top-k) |

Where our 126 us goes, against the time each stage would take at dense v10's
speed (526 us / 16 = 33 us for each 1/16 of the bytes):

| stage | ours | at dense speed | gap |
|---|---|---|---|
| score (read bounds) | 40.6 us | 33 us | 1.2x |
| select (top-k) | 30.1 us | ~0 (no bytes) | the whole 30 us |
| attend (2048 tokens) | 54.9 us | 33 us | 1.7x |

So the gap to Quest is select (a radix top-k on 8 of 40 SMs) and attend (too
little work per block at 2,048 tokens). Both are on the
[roadmap](../docs/roadmap.md): rescore every N steps, a two-level top-k.
Quest's dense layer on a 4090 reads ~4x our bytes on a ~3x faster GPU, so its
fixed costs are a similar share; the gap is not explained by GPU size.
(Estimate, not measured.)

Quest end to end, 32K and budget 2048 on an RTX 6000 Ada: 1.74x (fp16 weights),
2.23x (4-bit weights). We have no end-to-end number yet; our estimate for 1 user
x 32K with int8 + sparse is ~43 ms vs ~95 ms per token with a cuBLAS attention
([`attention-summary.md`](attention-summary.md), section 7).

### Accuracy

| test | ours (Qwen3-4B) | Quest |
|---|---|---|
| retrieval | needle at 16K: v2 found it 3/3 at 1024 tokens; 4096 tokens gave 24/24 tokens identical to dense; v1 0/3 | passkey 10K (LongChat-7B): 65 / 99 / 99 / 99 / 100% at 32 / 64 / 128 / 256 / 512 tokens |
| long context | none yet | passkey 100K (Yarn-Llama-2-7b-128k): 88 / 92 / 96 / 100 / 100% at 256 to 4096 tokens; H2O, TOVA, StreamingLLM all <= 10% |
| benchmark suite | none yet | LongBench: comparable to the full cache at 1/5 to 1/10 of the tokens |

Same direction: selecting by page bounds keeps retrieval working at a few
percent of the cache, where eviction methods fail. Ours is one prompt style and
one needle; RULER or LongBench subsets are on the roadmap.

## 3. 4-bit weight matmul vs Marlin

The ideal speedup is fp16 bytes / 4-bit bytes. Ours is 3.0x, not 4x, because
`lm_head` stays fp16 in every format. Marlin's 3.87x counts the group scales.

| | GPU | batch | speedup over fp16 | ideal | % of ideal |
|---|---|---|---|---|---|
| **ours** | T4 | 1 | 2.5x (29.7 -> 11.7 ms) | 3.0x | 84% |
| **ours** | T4 | 8 | 2.5x (34.2 -> 13.7 ms) | 3.0x | 85% |
| Marlin | A10 | up to 16-32 | ~3.9x | 3.87x | ~100% |
| Marlin in vLLM | A10 | 16 | 2.8x end to end | | |

Where we lose: the short-K layer (`qkv_proj`, K = 2560) is at ~55% of floor.
Marlin targets sm_80 and later and keeps loads in flight with asynchronous
copies (`cp.async`) in a multi-stage pipeline. sm_75 has no `cp.async`, so on
a T4 that part has to be done with plain loads and double buffering. Source: [`kernels-cuda-T4.md`](kernels-cuda-T4.md).

## 4. Serving: how much of the bandwidth floor decode reaches

![% of the bandwidth floor per GPU](plots/serving-floor-by-gpu.png)

Floor = time to read the bytes once at peak bandwidth. Ours counts weights only
(prompts are ~600 tokens, so the KV cache is ~1% of the bytes). The paper counts
weights + KV.

| | engine | model | % of floor, 1 user |
|---|---|---|---|
| **ours, T4** | vLLM fp16 / AWQ | Qwen3-4B | 68% / 53% |
| **ours, M4** | MLX bf16 / 8-bit / 4-bit | Qwen3-1.7B | 67% / 71% / 65% |
| arXiv 2605.30571, L4 | PyTorch (SDPA) | Qwen2.5-7B, ctx 2048 | 81% |
| same, L40S | | | 72% |
| same, A100 | | | 31% |
| same, H100 | | | 27% (23.5% at 16K) |

The pattern: the faster the GPU, the less of its floor batch-1 decode reaches.
At H100 speed a layer's bytes take a few microseconds, so CPU launch overhead
and small kernels dominate. The paper reports CUDA Graphs give 1.26x on an H100
but only 1.03x on an L4. A T4 sits with the L4: slow enough that the bytes
dominate, which is why 68-91% is reachable here. It also means kernel tricks
that pay off on a T4 can vanish on an H100 unless launches are batched.

The paper's H100 per-kernel numbers (Llama-3-8B shape, ctx 2048): SDPA
36 us per layer, FlashInfer 48 us, FA3 79 us. At that size all three are
latency-bound, not bandwidth-bound.

## What we could not compare

- **T4 serving numbers online.** We found none with a primary source and a
  matching setup, so we compare against our own vLLM runs.
- **FlashInfer on a T4.** It would not link on Kaggle.
- **End to end with our kernels.** They have not run inside a model yet: the
  first item on the [roadmap](../docs/roadmap.md).

## Sources

- Quest: Tang et al., [arXiv 2406.10774](https://arxiv.org/abs/2406.10774) (kernel on RTX 4090, CUDA 12.2; end to end on RTX 6000 Ada)
- Flash-Decoding: [Stanford CRFM blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html), also on the [PyTorch blog](https://pytorch.org/blog/flash-decoding/)
- FlashInfer: [introduction blog post](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html)
- Batch-1 decode efficiency across GPUs: [arXiv 2605.30571](https://arxiv.org/abs/2605.30571)
- Marlin: [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin)
- GQA: Ainslie et al., [arXiv 2305.13245](https://arxiv.org/abs/2305.13245)

Graphs: `make plots` (published numbers are constants in
[`../notebooks/plot_attention.py`](../notebooks/plot_attention.py), ours are
read from the tables here).
