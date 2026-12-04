# Roadmap: open experiments

What we know, what is still open, and how we'd measure each item. Pick an item,
follow [`workflow.md`](workflow.md), and update this file when it lands. Negative
results count: record them and strike the item through.

Status: **next** = the strongest candidates now; **open** = worth doing.

## Where a decode step's time goes today (Qwen3-4B fp16, 1 user, T4)

| part | time | source |
|---|---|---|
| matmuls (36 layers + `lm_head`) | 29.7 ms of 37.4 ms per token | [`kernels/README.md`](../kernels/README.md) |
| attention at short context | small; at 32K: +19 ms (v10 fp16), +10.7 ms (int8) | [`results/attention-summary.md`](../results/attention-summary.md) |
| everything else (norms, sampling, scheduling) | ~7.7 ms at short context | same |
| prefill (TTFT) | 239 ms for a ~600-token prompt (vLLM) | [`results/README.md`](../results/README.md) |

So at short context the matmuls dominate. At long context attention takes
over. TTFT depends on prefill, which nothing here has touched yet.

## 1. End to end: run our kernels inside a model

| item | status | why | how to measure |
|---|---|---|---|
| Wire v10 / v11 into a decode loop (PyTorch custom op in the HF transformers path, or a minimal engine) | **next** | every kernel number so far is standalone; TPOT is only estimated | TTFT / TPOT with `inferlab-bench`, dense vs int8 vs sparse, 1-32 users, 4K-32K context |
| Same for the 4-bit tensor-core matmul | open | 13.7 ms at 8 users vs vLLM's AWQ 33 ms TPOT: how much survives end to end? | as above, `chat` workload |

## 2. Decode attention

| item | status | why | how to measure |
|---|---|---|---|
| Template kernels on G (query heads per KV head): 2, 3, 5, 6, 8 | **next** | G = 4 is hard-coded. G = 3, 6 and 8 cover Llama 3.2, Qwen3-30B-A3B, gpt-oss and the Inkling family's full layers | CPU-reference check for every G; `bench_attention` / `bench_sparse` on each model's shape |
| Head dim 64 and 256 | open | gpt-oss (64); Gemma 3 and Qwen3-Next (256) | same |
| Relative position bias (Inkling style: learned, by distance, up to 1024 back) | open | the one Inkling feature our kernels lack; it also enters the page bounds of the newest pages | bias in the CPU reference first, then the kernels |
| Cut score + select's fixed ~41-47 us: rescore every N steps and reuse the page set | **next** | it is 55% of a sparse step at 1024 tokens | time per step and needle / mass kept vs N |
| Two-level top-k (more than one block per sequence and KV head) | open | select uses 8 of 40 SMs | select time |
| Long-context accuracy beyond one needle (RULER / LongBench subsets on Qwen3-4B) | open | one prompt style and one needle so far | task scores for dense, int8, v2 at 1024 / 2048 / 4096 |
| int8 dense timing gap: ~168 us (`bench_sparse`) vs ~205 us (`bench_attention`) on the same data | open | unexplained | same split sizes in both benches, `ncu` |
| Paged KV cache (block table, as vLLM) | open | needed for a real engine; v11 already works in 16-token pages | overhead vs contiguous |

Done: v0-v10 dense, int8 cache, v11 sparse with policy v2.
~~Fused score + select~~ (run 10, slower). ~~Softmax stats in two kernels~~ (run 11, no gain).

## 3. Decode matmul

| item | status | why | how to measure |
|---|---|---|---|
| 4-bit tensor-core kernel on short K (`qkv_proj`, K = 2560: ~55% of floor) | open | fewer warps per row, more rows per warp, double-buffered loads | `bench_gemv` per layer shape |
| W4A8: 4-bit weights unpacked to int8, multiplied with `dp4a` / int8 tensor cores | open | fewest bytes and integer math (QServe) | `bench_gemv`, accuracy vs fp16 |
| Fuse SiLU and the next layer's input quantization into the matmul | open | saves passes over activations | per-step time |

## 4. Prefill (TTFT)

| item | status | why | how to measure |
|---|---|---|---|
| int8 tensor-core matmul (`mma` m8n8k16 s8, 130 TOPS on T4) for prefill | open | prefill is compute-bound; 4-bit weights don't help TTFT (AWQ's TTFT is slightly worse) | TTFT at 600 / 4K / 16K-token prompts |
| Prefill attention on the T4 | open | FlashAttention 2 and later target newer GPUs. What do SDPA and vLLM actually run on sm_75, and how far from the compute limit is it? | prefill attention time vs prompt length |

## 5. Serving and the model around the kernels

| item | status | why | how to measure |
|---|---|---|---|
| Speculative decoding with a learned draft (EAGLE) or an MTP head | open | n-gram drafts did nothing with thinking on (2-3% accepted). Inkling-2-Mini ships an MTP head (`mtp.safetensors`) | acceptance rate, TPOT, `chat` and `repeat` workloads |
| GPTQ-Int4 vs AWQ for Qwen3-4B on the T4 (vLLM) | open | a published Qwen2.5-3B GPTQ run reached 711 tok/s at 32 users; which part is the model and which the 4-bit kernel? | `chat` workload, same model, both formats ([`serving-vs-online.md`](../results/serving-vs-online.md)) |
| llama.cpp vs MLX on the M4 with the same Qwen3-1.7B | open | llama.cpp reaches 77-83% of the M4's floor on Llama-2-7B, our MLX runs 65-71% on a 1.7B model: engine or model size? | `llama-bench` and `inferlab-local`, TPOT and % of floor |
| `shared` workload (prefix caching) and `awq_dp2`, `no_prefix_tp1` variants | open | in the Kaggle notebook, never run | `make kaggle-notebook`, then `make results` |

## 6. Other models

From [`results/attention-summary.md`](../results/attention-summary.md), section 8:
- **The design point.** Full-attention layers in current models are GQA with head
  dim 128.
- **The trend.** Newer models put few full layers among many window or linear
  layers (Gemma 3, gpt-oss, Qwen3-Next, Inkling).
- **What fits a T4 for real-K/V tests.** Qwen3-4B, Llama 3.2 3B, Phi-4-mini and
  SmolLM3-3B fit at fp16. Bigger models (Inkling family, Qwen3-30B-A3B, gpt-oss)
  are benchmarked as shapes on random data.
- **Out of scope until we have different kernels:** MLA (DeepSeek, Kimi) and
  linear attention.
