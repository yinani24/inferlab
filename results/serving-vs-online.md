# Serving: our runs vs published runs on the same GPUs

Our serving numbers ([`README.md`](README.md)) next to numbers other people
published for the **same hardware**: a Tesla T4 and a base Apple M4. Nobody has
published vLLM numbers for Qwen3-4B on a T4, or mlx-lm numbers for Qwen3-1.7B on
a base M4, so the closest models are used: Qwen2.5-3B / 7B, and Llama-2-7B in
llama.cpp's own scoreboards.

Different models have different sizes, so each metric is also normalized:
- **Decode (TPOT): % of the bandwidth floor.** Floor = bytes of weights read per
  token / peak bandwidth (T4 320 GB/s, M4 120 GB/s). Bytes are the model's
  weight files on Hugging Face. Qwen2.5-7B-AWQ's untied input embedding table
  (1.09 GB) is left out, since a step reads one row of it.
- **Prefill (TTFT): estimated TFLOPS** = 2 x parameters x prompt tokens / TTFT.
  This is an estimate. Our TTFT also includes HTTP and scheduling time, so it
  understates our prefill speed.

Published numbers were read on 2026-12-04. Each source is linked below its
table. "Personal repo" means one person's run, not reviewed.

![Decode vs published runs on the same GPUs](plots/serving-vs-online.png)

## T4: time to first token (TTFT)

| run | model | prompt | TTFT, 1 user | est. prefill TFLOPS (% of 65) |
|---|---|---|---|---|
| **ours, vLLM fp16** | Qwen3-4B | ~600 tokens | **239 ms** | **20.2 (31%)** |
| **ours, vLLM AWQ** | Qwen3-4B 4-bit | ~600 | **257 ms** | **18.8 (29%)** |
| vLLM fp16 [1] | Qwen2.5-3B | 541 | 242 ms | 13.8 (21%) |
| vLLM GPTQ-Int4 [1] | Qwen2.5-3B 4-bit | 541 | 233 ms | 14.3 (22%) |
| llama.cpp, `pp512` [4] | Llama-2-7B Q4_0 | 512 | 1,219 tokens/s | 16.4 (25%) |

**Our TTFT matches the closest published run** (239 vs 242 ms for a ~600 vs 541
token prompt) on a model 30% larger. 4-bit weights barely move TTFT (ours +8%,
theirs -4%): prefill is limited by math, and the 4-bit weights are unpacked to
fp16 before it.

## T4: decode (TPOT) at 1 user

| run | model | GB read per token | TPOT | tokens/s | % of floor |
|---|---|---|---|---|---|
| **ours, vLLM fp16** | Qwen3-4B | 8.12 | **37.4 ms** | **26.8** | **68%** |
| **ours, vLLM AWQ** | Qwen3-4B 4-bit | 2.68 | **15.9 ms** | **63.1** | **53%** |
| vLLM fp16 [1] | Qwen2.5-3B | 6.17 | 44.9 ms | 22.0 | 43% (the author calls this run "anomalously slow") |
| vLLM GPTQ-Int4 [1] | Qwen2.5-3B 4-bit | 2.07 | 13.1 ms | 71.5 | 49% |
| vLLM AWQ, Marlin kernel [2] | Qwen2.5-7B 4-bit | 4.48 | 26.6 ms | 38 | 53% |
| llama.cpp, `tg128` [4] | Llama-2-7B Q4_0 | 3.82 | 21.6 ms | 46.4 | 55% |

**Our fp16 decode is the most efficient T4 run we found**, and our AWQ matches the
other 4-bit runs (49-55%). On a T4, 4-bit decode reaches only about half of its
floor in every engine: unpacking weights costs instructions the T4 doesn't have
to spare. Our own 4-bit matmul kernel reaches 83% of floor at 1 user
([`kernels-cuda-T4.md`](kernels-cuda-T4.md)), so the room is in the kernel, not
the hardware.

## T4: many users (throughput)

| run | model | users | tokens/s total | TPOT |
|---|---|---|---|---|
| **ours, vLLM fp16** | Qwen3-4B | 32 / 64 | **215 / 222** | 135 / 194 ms |
| **ours, vLLM AWQ** | Qwen3-4B 4-bit | 32 / 64 | **271 / 292** | 104 / 203 ms |
| **ours, 2 T4s (tensor parallel)** | Qwen3-4B | 64 | **469** | 128 ms |
| vLLM fp16 [1] | Qwen2.5-3B | 32 | 448 | 63 ms |
| vLLM GPTQ-Int4 [1] | Qwen2.5-3B 4-bit | 32 | 711 | 41 ms |
| vLLM AWQ [2] | Qwen2.5-7B 4-bit | 64 | 864 | 74 ms (~8-token prompts) |

**Here we are 2-2.6x behind the published runs.** Our reading of why (an
estimate, not measured):
- **KV cache size.** Qwen3-4B has 8 KV heads; Qwen2.5-3B has 2. Per token that
  is 147 KB vs 37 KB of KV cache, 4x more. At 32 users each decode step reads
  ~3 GB of KV cache on top of the weights. Ours also fits fewer sequences: one T4
  holds 30,720 tokens, so at 64 users requests queue.
- **Attention on a T4.** With many users and long sequences, attention is a large
  share of the step. vLLM's Triton attention kernel was the slowest we measured
  on a T4 (318 ms per step at 1 x 32K, vs 19 ms for our v10:
  [`attention-summary.md`](attention-summary.md)).
- Run [2] used ~8-token prompts, so it had almost no prefill or KV cache. Its
  number is an upper bound, not a like-for-like comparison.

So the batch gap comes from the model's KV layout and vLLM's attention on this
GPU, not from the weights. It is also where our attention kernels would help
most once they run inside a model.

## M4: TTFT and decode

| run | model | TTFT / prefill | est. prefill TFLOPS | decode tokens/s | % of floor |
|---|---|---|---|---|---|
| **ours, MLX bf16** | Qwen3-1.7B | **591 ms** (~600 tokens) | **3.5** | **23.4** | **67%** |
| **ours, MLX 8-bit** | Qwen3-1.7B | **592 ms** | **3.5** | **46.4** | **71%** |
| **ours, MLX 4-bit** | Qwen3-1.7B | **572 ms** | **3.6** | **79.8** | **65%** |
| llama.cpp F16 [5] | Llama-2-7B | 230 tokens/s (`pp512`) | 3.1 | 7.43 | 83% |
| llama.cpp Q8_0 [5] | Llama-2-7B | 224 tokens/s | 3.0 | 13.5 | 81% |
| llama.cpp Q4_0 [5] | Llama-2-7B | 221 tokens/s | 3.0 | 24.1 | 77% |
| oMLX, 4-bit [6] | Llama-3.2-3B | 478 tokens/s (1K context) | | 48.4 | |

- **Prefill: ours is level with llama.cpp** (3.5 vs 3.0 estimated TFLOPS).
- **Decode: llama.cpp gets 77-83% of the M4's floor, ours 65-71%.** Part of this
  is model size: a 1.7B model's step is short (12-43 ms), so fixed per-token
  costs (sampling, the server, Python) take a bigger share than in a 7B model's
  41-135 ms step. Our runs also generate with thinking on and include the HTTP
  server. Running llama.cpp on the same Qwen3-1.7B would separate engine from
  model size: on the [roadmap](../docs/roadmap.md).

## For scale: the same models on bigger GPUs

Qwen's own speed benchmark [7] (batch 1, decode-heavy): Qwen3-4B runs at 133
tokens/s in bf16 and 200 in AWQ with SGLang on an NVIDIA H20. That is 5x and 3x
our T4 for ~12x the memory bandwidth (4.0 TB/s vs 320 GB/s), the batch-1
pattern from [`published-comparison.md`](published-comparison.md): big GPUs
reach a smaller share of their floor at 1 user. mlx-lm's own table [3] has
Qwen3-4B on an M4 Max (546 GB/s): 52 / 87 / 135 tokens/s at bf16 / 8-bit /
4-bit.

## Sources

1. Qwen2.5-3B on a Kaggle T4, vLLM 0.31.0, 512 random input tokens (~541 with the chat template), 256 output, concurrency 1-32 (personal repo): [Debasish-87/quantization-benchmark](https://github.com/Debasish-87/quantization-benchmark). TTFT above 1 user is inflated by its prefix cache, so only the 1-user TTFT is used.
2. Qwen2.5-7B-Instruct-AWQ on a Colab T4, vLLM 0.34.0 with Marlin and CUDA graphs, ~8-token prompts, 128 output tokens (personal repo): [zhaoqiuyang/llm-inference-on-t4](https://github.com/zhaoqiuyang/llm-inference-on-t4).
3. mlx-lm benchmarks, M4 Max: [mlx-lm BENCHMARKS.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md).
4. llama.cpp CUDA scoreboard, Llama-2-7B Q4_0, Tesla T4 row, without flash attention: [ggml-org/llama.cpp#15013](https://github.com/ggml-org/llama.cpp/discussions/15013).
5. llama.cpp Apple Silicon scoreboard, base M4 row (120 GB/s, 10 GPU cores): [ggml-org/llama.cpp#4167](https://github.com/ggml-org/llama.cpp/discussions/4167).
6. oMLX benchmark, base M4, 16 GB (user-submitted): [omlx.ai/benchmarks/0mnlp30e](https://omlx.ai/benchmarks/0mnlp30e).
7. Qwen3 speed benchmark, NVIDIA H20: [qwen.readthedocs.io](https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html).

Weight sizes: the safetensors files of each model on Hugging Face; GGUF sizes from
llama.cpp's scoreboards (Llama-2-7B: F16 12.55 GiB, Q8_0 6.67 GiB, Q4_0 3.56 GiB).
Graph: `make plots` (published numbers are constants in
[`../notebooks/plot_attention.py`](../notebooks/plot_attention.py)).
