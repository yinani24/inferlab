# inferlab

A lab for making LLM inference faster on GPUs, done in the open: measure,
change one thing, measure again, and write down what happened, including what
didn't work.

Two levels:
- **Serving:** benchmark engines (vLLM, SGLang, MLX) and their options on real
  hardware: TTFT, TPOT and throughput against the memory-bandwidth floor.
- **Kernels:** write the hot loops ourselves (decode attention, decode matmul)
  in CUDA and Metal. Each one is checked against a CPU reference and measured
  against the hardware limit and against library implementations.

Hardware: an Apple M4 (MLX, Metal) and Kaggle's free Tesla T4s (CUDA). Everything
runs on hardware that needs no payment method.

| start here | for |
|---|---|
| [`docs/roadmap.md`](docs/roadmap.md) | open experiments and what's next |
| [`docs/workflow.md`](docs/workflow.md) | how to run an experiment, on Kaggle too |
| [`results/attention-summary.md`](results/attention-summary.md) | decode attention: everything so far, with graphs |
| [`results/serving-vs-online.md`](results/serving-vs-online.md) | TTFT, TPOT and throughput vs published runs on the same GPUs (T4, M4) |
| [`results/published-comparison.md`](results/published-comparison.md) | our kernels next to published ones (Quest, FlashInfer, Marlin, ...) |
| [`kernels/README.md`](kernels/README.md) | decode matmul (CUDA) and attention (Metal) |
| [`results/README.md`](results/README.md) | serving benchmark tables |

### Where things stand

| area | best so far | open |
|---|---|---|
| Decode attention (T4) | 90-92% of measured bandwidth (fp16), ~295 us per layer (int8), 5x faster than a cuBLAS matmul at 32K | other head-group sizes, running inside a model |
| Sparse attention (T4) | 2x at 16K with output identical to dense (needle test) | score + select fixed cost, broader accuracy tests |
| Decode matmul (T4) | fp16 at 98% of floor; 4-bit at 8 users 2.6x faster with tensor cores | short-K layers, W4A8 |
| Serving (M4, T4) | ~67% of peak bandwidth in vLLM / MLX decode | speculative decoding with a learned draft, prefix caching |
| Prefill / TTFT | measured, not optimized | int8 tensor cores, prefill attention |

## Quick start

```bash
make setup        # venv + package + MLX + pytest + matplotlib
make test         # unit tests, no GPU needed
make local        # benchmark bf16 / 8-bit / 4-bit on this Mac
make results      # rebuild results/README.md from every result file
```

## C++ kernels

[`kernels/`](kernels/README.md):

- **Decode attention** in C++ (CPU reference) and Metal, optimized step by step
  from 6 GB/s to ~104 GB/s on an M4, about 95%+ of the measured bandwidth ceiling.
- **Decode attention** in CUDA for the T4, v0 to v11: 90-92% of the measured
  bandwidth ceiling with an fp16 KV cache, ~295 us per layer with int8, and
  Quest-style sparse reads (2-3x faster on real Qwen3-4B K/V at 16K tokens).
  Summary with graphs: [`results/attention-summary.md`](results/attention-summary.md).
- **Decode matmul** in CUDA for the T4: fp16, 4-bit (W4A16) and int8 (W8A8) on
  Qwen3-4B's layer shapes. fp16 reaches 98% of the bandwidth floor at 1 user;
  moving the 4-bit math onto tensor cores makes 8 users 2.6x faster (35.1 → 13.7 ms
  of matmuls per decode step). Runs on Kaggle: `make kaggle-cuda-notebook`.

```bash
make kernels-test && make kernels-bench   # CPU tests + Metal (Mac)
make cuda-bench                          # CUDA (NVIDIA GPU)
make plots                               # redraw the attention graphs from results/
```

## Free GPUs: Kaggle notebook

[`notebooks/kaggle_vllm_t4.ipynb`](notebooks/kaggle_vllm_t4.ipynb) serves Qwen3-4B
with vLLM on Kaggle's two free T4s (no credit card). It is generated from the
`[kaggle]` section of `configs/variants.toml`: add a variant there, then
`make kaggle-notebook`.

1. kaggle.com → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the `.ipynb`
2. *Session options*: Accelerator **GPU T4 x2**, Internet **On** (phone-verified account)
3. *Run All*; download `results/` from the Output tab into this repo's `results/`
4. `make results` rebuilds the tables

## Layout

```
docs/roadmap.md           open experiments; docs/workflow.md: how to run one
docs/*-log.md             reasoning per kernel version
configs/variants.toml     hardware specs + experiments per target (local, kaggle, cloud)
src/inferlab/
  bench.py                load generator: TTFT, TPOT, tok/s across concurrency levels
  server.py               start engine subprocess, wait for /v1/models, always stop it
  config.py               load variants, build vLLM / SGLang commands
  local.py                Mac runner: download, quantize, serve with mlx_lm, bench
  compare.py              markdown tables, incl. % of peak memory bandwidth
notebooks/build_kaggle.py generates the Kaggle serving notebook from [kaggle]
notebooks/build_kaggle_cuda.py  Kaggle notebook for the CUDA kernels (+ real K/V, baselines)
notebooks/dump_qwen3_kv.py      real Qwen3-4B K/V for the CUDA benches + the needle accuracy test
notebooks/baselines_attention.py  PyTorch / cuBLAS / FlashInfer / vLLM attention on the same shapes
notebooks/plot_attention.py     graphs in results/plots/ from the result tables
tests/                    timing math vs a fake server; tables; every variant builds
kernels/                  CPU references, CUDA and Metal kernels, benches
results/                  serving JSON + tables, kernel result tables, plots/
```

## Workloads

| `--workload` | What it sends | Use it to test |
|---|---|---|
| `chat` | unique ~600-token prompts | baseline throughput and latency |
| `repeat` | "rewrite this code" tasks | n-gram speculative decoding |
| `shared` | ~1500-word shared system prompt + unique question | prefix caching / RadixAttention |

## Results

All tables: [`results/README.md`](results/README.md), rebuilt by `make results`.
Every decode step reads all the weights once, so the fastest possible time per
token is weight bytes / memory bandwidth. The tables compare each run to that floor.

What the runs so far show:

![Throughput per GPU vs speed per user, Qwen3-4B on a T4](results/T4-frontier.png)

- **Decode reaches ~67% of peak memory bandwidth** on both an M4 (MLX) and a T4
  (vLLM fp16). Halving the weight bytes roughly halves the time per token.
- **4-bit weights speed up decode, not the first token.** On the T4, AWQ is
  2.35x faster per token for 1 user, but its TTFT is slightly worse: prefill is
  limited by math, and the GPU unpacks 4-bit weights to fp16 before multiplying.
  AWQ also reaches only 53% of peak bandwidth (fp16: 68%) for the same reason.
- **Freed memory goes to the KV cache.** One T4 in fp16 holds 30,720 tokens of KV
  cache; at 64 users requests queue and TTFT reaches 10 s. AWQ (65,536 tokens) and
  two T4s (101,376) cut that to 4.2 s and 2.1 s.
- **Splitting a model over two T4s costs efficiency.** 1.69x faster per user, but
  0.84-0.91x tokens per GPU below 64 users: the T4s have no peer-to-peer link, so
  every layer's all-reduce crosses PCIe.
- **n-gram speculative decoding did nothing (2-3% of drafts accepted):** with
  thinking on, Qwen3 writes reasoning before copying any code, so guesses copied
  from the prompt fail. Thinking stays on; a learned draft model (EAGLE) is the
  speculative method that fits reasoning output.

### Against published runs on the same GPUs

Full tables, method and sources: [`results/serving-vs-online.md`](results/serving-vs-online.md).
Nobody has published Qwen3-4B on a T4 or Qwen3-1.7B on a base M4, so the
closest models stand in, and each metric is also normalized for model size.

![Serving decode vs published runs on the same GPUs](results/plots/serving-vs-online.png)

| metric | ours | published, same GPU | where we stand |
|---|---|---|---|
| **T4 TTFT**, 1 user, ~600-token prompt | 239 ms (Qwen3-4B fp16, vLLM) | 242 ms (Qwen2.5-3B fp16, vLLM, 541 tokens) | level, on a 30% larger model (est. 20 vs 14 TFLOPS of prefill) |
| **T4 TPOT**, 1 user, fp16 | 37.4 ms = 68% of floor | Qwen2.5-3B: 44.9 ms = 43% | ahead: the best T4 run we found |
| **T4 TPOT**, 1 user, 4-bit | 15.9 ms = 53% (AWQ) | 13.1 ms = 49% (3B GPTQ); 26.6 ms = 53% (7B AWQ); llama.cpp 7B Q4_0 55% | level: 4-bit reaches ~half of floor on a T4 in every engine |
| **T4 throughput**, 32 users | 215 tok/s fp16, 271 AWQ | 448 fp16, 711 GPTQ-Int4 (Qwen2.5-3B) | **behind 2-2.6x**: Qwen3-4B keeps 4x more KV cache per token (8 vs 2 KV heads), and vLLM's T4 attention is slow (estimate) |
| **M4 TTFT** (prefill) | est. 3.5 TFLOPS (Qwen3-1.7B, MLX) | est. 3.0 TFLOPS (Llama-2-7B, llama.cpp) | level |
| **M4 TPOT**, 1 user | 65-71% of floor (MLX, bf16 / 8 / 4-bit) | 77-83% (llama.cpp, Llama-2-7B F16 / Q8 / Q4) | behind: per-token overheads weigh more on a 1.7B model (guess) |

On bigger GPUs, Qwen's own benchmark puts Qwen3-4B at 133 tok/s (bf16) on an H20:
5x our T4 for ~12x the bandwidth.

### Decode attention kernels (T4)

Full write-up: [`results/attention-summary.md`](results/attention-summary.md).
Reasoning per version: [`docs/attention-log.md`](docs/attention-log.md).

![Our kernels vs library attention](results/plots/attention-vs-baselines-T4.png)

- **Dense v10 reaches 90-92% of the T4's measured bandwidth.** One decode step's
  attention over 36 layers at 1 user x 32K tokens: 10.7 ms with an int8 cache,
  19.1 ms fp16. A cuBLAS matmul takes 57.7 ms, PyTorch SDPA 70 ms and vLLM's
  Triton kernel 318 ms.
- **Sparse reads help on real K/V.** Reading 4096 of 16384 tokens per step:
  279 -> 136 us per layer, with output identical to dense in the needle test.
  Reading 1024: 83 us; the answer is still found, but the text drifts.
- **Score + select (~41-47 us) is now the floor.** Fusing them, or passing
  softmax stats between them, was correct but not faster.
- **TTFT is untouched**: all of this is decode. The kernels have not yet run
  inside a model, so end-to-end TPOT is an estimate (summary, section 7).

![Where a sparse step's time goes](results/plots/sparse-step-breakdown-T4.png)

- **Other models:** full-attention layers in current models (Qwen3, Llama 3,
  Thinking Machines' Inkling family) use GQA with head dim 128, our kernels'
  design point. Inkling-family models put one full layer among every six. What
  is missing is support for 3, 6 or 8 query heads per KV head (we have 4) and
  Inkling's relative position bias.

![Attention layout per model](results/plots/model-attention-layouts.png)

### Against published results

[`results/published-comparison.md`](results/published-comparison.md) maps each
step to the published technique it follows and normalizes both to their own
ideal: dense attention at 79% of spec bandwidth (FlashInfer reports "close to
100%"), sparse reads at 52% of their ideal speedup vs Quest's 88%, 4-bit matmul
at 85% vs Marlin's ~100%, and serving at 68% of the floor, in line with L4 / L40S
and above A100 / H100 at batch 1.

![Ours vs published](results/plots/published-comparison.png)

## Not yet verified

- Kaggle variants `awq_dp2`, `no_prefix_tp1` and the `shared` workload: in the
  notebook, not run yet.
- vLLM is unpinned, so a flag may need adjusting on a new version. SGLang commands
  are built by `config.py` (tests cover this) but no variant uses SGLang yet.
