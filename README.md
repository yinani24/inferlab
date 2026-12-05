# inferlab

A lab for making LLM inference faster on GPUs, done in the open: measure, change
one thing, measure again, and write down what happened, including what didn't
work.

**Hardware:** Kaggle's free Tesla T4s (CUDA) and an Apple M4 (MLX, Metal). Nothing
here needs a payment method.

**Models:**
- Qwen3-4B on the T4, served with vLLM.
- Qwen3-1.7B on the M4, served with MLX.
- The hand-written kernels use Qwen3-4B's attention and matmul shapes.

This page answers six questions:
1. What does "optimize" mean for prefill and for decode?
2. What did we do for prefill?
3. What did we do for decode?
4. How close to the hardware limit did we get?
5. What could we not do?
6. What made it hard?

It ends with our final numbers against published ones. Every number is quoted from
a file in [`results/`](results/). Estimates are labelled as estimates.

| result | numbers |
|---|---|
| **Decode kernels** | close to the hardware limit: matmul at 98% of the bandwidth floor, attention at 90-92% of the T4's measured bandwidth |
| **Serving** | level with or ahead of published single-user runs on the same GPUs; 2-2.6x behind at 32 users |
| **Prefill** | measured, not optimized |
| **Our kernels inside a model** | not run yet: our kernels have only been timed on their own |

---

## 1. Prefill and decode: two different limits

An LLM answers a request in two phases:

| | prefill | decode |
|---|---|---|
| what it does | reads the whole prompt at once and builds the KV cache | generates one token per step, per user |
| what it sets | **TTFT** (time to first token) | **TPOT** (time per output token) |
| work per weight read | one multiply-add per prompt token (~600 here) | one multiply-add per user in the batch (1 to 64 here) |
| limited by | **math** (compute-bound) | **memory reads** (memory-bound) |
| fastest possible | FLOPs / peak FLOPS | bytes / memory bandwidth |
| Qwen3-4B fp16 on a T4 | 2 x 4.0B params x 600 tokens = 4.8 TFLOP / 65 TFLOPS ≈ **74 ms** (estimate) | 8.12 GB of weights / 320 GB/s = **25.4 ms** |

So the two phases need opposite fixes:
- **Prefill** gets faster with more math per second: tensor cores, lower-precision
  math (int8), or more GPUs.
- **Decode** gets faster with fewer bytes per token:
  - **Read fewer bytes:** 8- or 4-bit weights, an int8 KV cache, or sparse
    attention that reads only part of the cache.
  - **Read at closer to full bandwidth:** better kernels.
  - **Get more from each read:** batching (more users per read of the weights)
    and speculative decoding (more tokens per step).

Decode also reads the **KV cache**, which grows with context. Qwen3-4B keeps
147 KB per token, so at 32K tokens one sequence's cache is 4.8 GB, more than half
the weights. At short context the matmuls dominate a decode step. At long
context attention does.

---

## 2. Prefill: what we did

We measured prefill but wrote no prefill kernels. What we found, from
[`results/README.md`](results/README.md):

| change | TTFT, 1 user, ~600-token prompt | what it shows |
|---|---|---|
| T4, vLLM fp16 (baseline) | 239 ms (est. 20 TFLOPS, 31% of the 65 TFLOPS fp16 peak) | includes HTTP and scheduling, so it understates the prefill speed |
| T4, 4-bit weights (AWQ) | 257 ms | **4-bit makes prefill slightly slower.** Prefill is compute-bound, and the weights are unpacked to fp16 before the math |
| T4, 2 GPUs (tensor parallel) | 164 ms (1.46x faster) | **More GPUs help prefill:** each does half the math |
| M4, MLX bf16 / 8-bit / 4-bit | 591 / 592 / 572 ms | same lesson as AWQ: fewer weight bytes don't change TTFT |

**With many users, TTFT depends mostly on how many requests fit in memory:**
- At 64 users, TTFT reaches 10.0 s in fp16, because requests wait in a queue.
- The KV cache holds 30,720 tokens on one T4 in fp16, 65,536 with AWQ (smaller
  weights leave more room) and 101,376 on two T4s.
- TTFT at 64 users falls with it: 10.0 s, 4.2 s and 2.1 s.

So under load, the biggest TTFT lever is memory for the KV cache, not prefill
math.

**Not done:** an int8 tensor-core prefill matmul (130 TOPS on a T4, twice fp16),
prefill attention for the T4, and prefix caching (the `shared` workload is built
but has not been run). All are on the [roadmap](docs/roadmap.md), section 4.

---

## 3. Decode: what we did

Three levels: serving options in existing engines, then our own attention and
matmul kernels.

### 3a. Serving options (vLLM on the T4, MLX on the M4)

| change | TPOT at 1 user | % of the bandwidth floor | throughput |
|---|---|---|---|
| T4 fp16 (baseline) | 37.4 ms | 68% | 222 tok/s at 64 users |
| T4 4-bit (AWQ) | **15.9 ms (2.35x faster)** | 53% | 292 tok/s |
| T4 x 2, tensor parallel | 22.2 ms (1.69x faster per user) | 58% | 469 tok/s, but 0.84-0.91x per GPU below 64 users |
| M4 bf16 / 8-bit / 4-bit | 42.9 / **21.5** / **12.5 ms** | 67 / 71 / 65% | |
| T4 n-gram speculative decoding | 36.4 vs 38.3 ms (1 user); **65.5 vs 50.4 ms (8 users)** | | only 2-3% of the guessed tokens were accepted |

![Throughput per GPU vs speed per user, Qwen3-4B on a T4](results/T4-frontier.png)

What we learned:
- **Halving the weight bytes about halves TPOT.** That is what memory-bound means.
- **4-bit weights reach only about half the floor on a T4** (53% vs 68% for fp16).
  Each 4-bit weight has to be unpacked before it is used, and the T4 runs short
  of instructions to do it. Section 3c fixes this at the kernel level.
- **Two T4s cost efficiency.** They have no direct link, so every layer's
  all-reduce crosses PCIe.
- **n-gram speculative decoding guesses the next tokens by copying from the
  prompt.** It did nothing here: with thinking on (which stays on), Qwen3 writes
  reasoning before it copies any code, so the copied guesses fail.

### 3b. Decode attention kernels

Each decode step, a new query reads its sequence's whole KV cache. That is about
1 FLOP per byte read, so these kernels are judged by bandwidth: how close they
get to the GPU's memory speed. Full write-up:
[`results/attention-summary.md`](results/attention-summary.md).
Reasoning per version: [`docs/attention-log.md`](docs/attention-log.md).

Each version changes one thing. CUDA, T4, 1 user x 32K tokens, per layer:

| version | change | time | why it mattered |
|---|---|---|---|
| v0 | one thread per query head | 218,893 us | baseline |
| v1 | a warp per row, coalesced loads | 2,417 us | neighbouring threads now read neighbouring bytes |
| v2 | GQA: each KV row read once for its 4 query heads | 2,947 us | 4x fewer bytes, but only 32 blocks for 40 SMs |
| **v3** | **split the sequence across blocks (flash-decoding)** | **537 us** | the whole GPU is busy: 91% of measured bandwidth |
| v5-v8 | int8 KV cache, then cheaper int8 math | 705 -> 345 us (int8) | half the bytes paid off only once the math stopped being the limit |
| **v10** | **Q.K on tensor cores** | **532 us fp16, 298 us int8** | fewer instructions; 91% (fp16) of measured bandwidth |
| **v11** | **sparse: read only the pages likely to matter (Quest-style)** | **107-126 us** at a 1024-2048-token budget | 4.2-4.9x less time, nothing evicted |

The same ladder in Metal on the M4 went from 6 to ~104 GB/s, about the measured
ceiling ([`kernels/README.md`](kernels/README.md)).

![Our kernels vs library attention](results/plots/attention-vs-baselines-T4.png)

**Against libraries on the same T4** (36 layers, 1 x 32K):
- Ours: 19.1 ms (fp16), 10.7 ms (int8).
- cuBLAS matmul: 57.7 ms. PyTorch SDPA: 70 ms. vLLM's Triton kernel: 318 ms.

**On real Qwen3-4B K/V at 16K tokens**, with a needle-in-a-haystack test for
accuracy:

| attention | time per layer | needle found | tokens identical to dense (3 depths) |
|---|---|---|---|
| dense v10 fp16 | 279 us | 3/3 | 24, 24, 24 |
| int8 cache | 168 us | 3/3 | 24, 24, 24 |
| sparse, 4096 tokens | 136 us (2.0x) | 3/3 | **24, 24, 24** |
| sparse, 1024 tokens | 83 us (3.3x) | 3/3 | 18, 14, 24 (text drifts) |
| sparse v1 (no first / last pages kept), 1024 | | **0/3** | 2, 3, 3 |

Always keeping the first page (attention sink) and the last 4 pages (the question)
is what made sparse reads accurate.

### 3c. Decode matmul kernels

The linear layers are most of a decode step: 29.7 ms of vLLM's 37.4 ms TPOT for
Qwen3-4B fp16. The other ~7.7 ms is attention, norms, sampling and scheduling.
One full Qwen3-4B step, matmuls only, T4 (from
[`results/kernels-cuda-T4.md`](results/kernels-cuda-T4.md)):

| format | 1 user | 8 users |
|---|---|---|
| fp16 | 29.7 ms (98% of floor) | 34.2 ms (85%) |
| 4-bit, CUDA cores | 11.4 ms (85%) | 35.1 ms (28%): no faster than fp16 |
| **4-bit, tensor cores** | 11.7 ms (83%) | **13.7 ms (72%): 2.5x faster than fp16** |
| int8 (`dp4a`) | 16.9 ms (95%) | 19.3 ms (83%) |

The lesson: **a 4-bit weight is a quarter of the bytes but still needs one
multiply-add per user.** At 8 users the T4 runs out of arithmetic before
bandwidth. Tensor cores do 8 users' math in one instruction, so 8 users cost about
the same as 1. Two bit tricks keep the unpack cheap (a magic-number fp16
conversion and interleaved nibbles); see [`kernels/README.md`](kernels/README.md).

---

## 4. How far we got

Each part against its own hardware limit. Kernel rows use the T4's measured
bandwidth (~278 GB/s) or the M4's (~100 GB/s); serving rows use the spec (320 /
120 GB/s).

| part | best | of the limit |
|---|---|---|
| decode matmul, fp16, 1 user | 29.7 ms per step | **98%** of the bandwidth floor |
| decode matmul, 4-bit, 8 users | 13.7 ms per step | 72% |
| dense decode attention (T4) | 532 us per layer at 1 x 32K | **91%** of measured bandwidth (79% of spec) |
| dense decode attention (M4, Metal) | ~104 GB/s | ~100% of measured bandwidth |
| sparse attention, 32K, 2048-token budget | 4.2x faster than dense | 52% of the 8x ideal |
| serving decode, T4 fp16 / AWQ | 37.4 / 15.9 ms | 68% / 53% of the bandwidth floor |
| serving decode, M4 | 12.5-42.9 ms | 65-71% |
| serving prefill, T4 | 239 ms TTFT | ~31% of fp16 peak (estimate) |

**What it could add up to (estimate):** at 1 user x 32K tokens, attention adds
57.7 ms per token with a cuBLAS baseline (~95 ms TPOT). With our int8 kernel it adds
10.7 ms (~48 ms TPOT), and with int8 plus sparse reads 5.1 ms (~43 ms). That is
about 2.2x per token at long context. It is a projection: the kernels have not run
inside a model yet.

---

## 5. What we could not do

- **Run our kernels inside a model.** Every kernel number is standalone, so
  end-to-end TPOT with them is an estimate. This is the top roadmap item.
- **Speed up prefill.** No prefill kernel yet; TTFT is measured only.
- **Match published throughput under load.** At 32 users we are 2-2.6x behind
  published Qwen2.5-3B runs on a T4 (section 7). Our guess, not measured:
  Qwen3-4B keeps 4x more KV cache per token, and vLLM's attention is slow on a T4.
- **Make the sparse fixed cost small.** Scoring and selecting pages takes ~41-47 us
  per layer whatever the budget. Two attempts to cut it (fused kernels, passing
  softmax stats between them) were correct but not faster.
- **The short 4-bit layer.** `qkv_proj` stays at ~55% of floor: each warp gets too
  little of the row to hide its setup.
- **Speculative decoding that works.** n-gram drafts failed with thinking on. A
  learned draft model (EAGLE) or an MTP head has not been tried.
- **Other models.** The kernels assume 4 query heads per KV head and head dim
  128 (Qwen3-4B's shape). Llama 3.2 (3), Qwen3-30B-A3B and gpt-oss (8), and head
  dims 64 / 256 need new versions.
- **Broad accuracy.** Sparse accuracy rests on one needle test. int8 KV is close
  to fp16 in most layers, but off by 0.47 in layer 35, where keys have outlier
  channels.
- **Some comparisons.** FlashInfer would not build on Kaggle, so there is no
  same-GPU number for it. Three Kaggle variants (`awq_dp2`, `no_prefix_tp1`,
  `shared`) are built but have not been run.

---

## 6. What made it hard

- **The T4 is old (sm_75).**
  - No bf16, so models run in fp16, and anything over ~4B parameters doesn't fit
    in 16 GB for real-data tests.
  - Marlin and FlashAttention 2+ target sm_80 and newer. sm_75 has no
    asynchronous copies (`cp.async`), so their load pipelines had to be rebuilt
    with plain loads.
  - FlashInfer would not link (`-lcuda`).
- **No NVIDIA GPU at hand.**
  - All CUDA work runs as Kaggle notebooks that embed the sources. A run can wait
    over an hour in the queue, then takes 25-35 minutes.
  - Kaggle is also the only place the CUDA code runs; CI only compiles it.
- **Noisy clocks.** The T4's clock moves under its 70 W cap, so runs differ by
  2-5%. We compare versions only within one run and treat smaller gaps as ties.
- **The bottleneck moves.** Halving the bytes (int8 KV) made the attention kernel
  limited by instructions instead (705 us, slower than fp16). Ruling out causes
  one version at a time found it: not the softmax math (v6) but the warp shuffles
  (v7: 705 -> 320 us).
- **Small kernels punish extra steps.** Fusing kernels removed little work (one
  launch gap) but added fences, atomics and waits on the slowest block, which were
  slower. This happened in v9 and twice in v11.
- **Speed vs accuracy.** The first sparse policy found the needle 0/3 times.
  Kernel error alone didn't show it: errors compound across 36 layers, so it took
  a test that runs the approximation inside the model.
- **No paid cloud.** Modal needs a payment method for GPUs, so it was removed.
  Everything runs on Kaggle's free T4s and the M4.
- **Nobody publishes our exact setup.** No one has published Qwen3-4B on a T4, so
  the comparisons below use the closest models and normalize each to its own
  limit.

---

## 7. Final result vs published

Two write-ups:
- [`results/serving-vs-online.md`](results/serving-vs-online.md): serving runs
  others published on the **same GPUs** (T4, M4).
- [`results/published-comparison.md`](results/published-comparison.md): our
  kernels against the published technique each one follows.

Different models and GPUs are made comparable by scoring each against its own limit.

![Serving decode vs published runs on the same GPUs](results/plots/serving-vs-online.png)

| metric | ours | published | where we stand |
|---|---|---|---|
| **T4 TTFT**, 1 user | 239 ms (Qwen3-4B fp16, ~600 tokens) | 242 ms (Qwen2.5-3B fp16, 541 tokens) | **level**, on a 30% larger model |
| **T4 TPOT**, 1 user, fp16 | 37.4 ms = 68% of floor | Qwen2.5-3B: 44.9 ms = 43% | **ahead**: the best T4 run we found |
| **T4 TPOT**, 1 user, 4-bit | 53% of floor (AWQ) | 49-55% (GPTQ, AWQ, llama.cpp) | **level** |
| **T4 throughput**, 32 users | 215 tok/s fp16, 271 AWQ | 448 fp16, 711 GPTQ-Int4 (Qwen2.5-3B) | **behind 2-2.6x** |
| **M4 TTFT** | est. 3.5 TFLOPS (Qwen3-1.7B) | est. 3.0 TFLOPS (llama.cpp, Llama-2-7B) | **level** |
| **M4 TPOT**, 1 user | 65-71% of floor | 77-83% (llama.cpp, Llama-2-7B) | **behind** (a 1.7B model's short step may be part of it; guess) |
| **batch-1 decode across GPUs** | T4 68%, M4 65-71% of floor | L4 81%, L40S 72%, A100 31%, H100 27% | in line with the small GPUs |
| **dense attention** | 79% of spec bandwidth | FlashInfer: "close to 100%" | **close** |
| **attention vs libraries, same T4** | 10.7-19.1 ms per step | SDPA 70 ms, vLLM Triton 318 ms (our runs) | **ahead** |
| **sparse attention**, 32K, 2048 tokens | 4.2x = 52% of the 8x ideal | Quest: 7.03x = 88% | **behind**: our page select takes 30 us vs Quest's 5-10 |
| **4-bit matmul vs fp16** | 2.5x = 85% of the 3.0x ideal | Marlin: ~3.9x = ~100% | **behind**: short layers |

![Ours vs published, each against its own ideal](results/plots/published-comparison.png)

**Bottom line:**
- **Single user:** our kernels and serving runs are close to the hardware limit
  and match or beat published runs on the same GPUs.
- **Behind** in three places:
  - many users at once (KV cache size and attention inside vLLM)
  - sparse page selection
  - short 4-bit layers
- **Unmeasured:** whether the kernel gains survive inside a running model.

---

## Next: other models

The next goal is running other models. What that needs, from
[`results/attention-summary.md`](results/attention-summary.md), section 8, and
[roadmap](docs/roadmap.md) section 6:
- **What already fits.** Most current models' full-attention layers use GQA with
  head dim 128, our kernels' design point.
- **What's missing.**
  - Group sizes other than 4: Llama 3.2 needs 3, Qwen3-30B-A3B and gpt-oss need 8.
  - Head dims 64 and 256.
  - Relative position bias, for the Inkling family.
- **What fits on a T4 for real-data tests:** models up to ~4B parameters. Bigger
  ones can be timed only on their shapes, with random data.

## Running it

```bash
make setup   # venv + package + MLX + pytest + matplotlib
make test    # unit tests, no GPU needed
make local   # serving benchmark on this Mac
make plots   # redraw the graphs from results/
```

The experiment loop, the Kaggle notebooks, the benchmark workloads and the
repo layout are in [`docs/workflow.md`](docs/workflow.md). Open experiments:
[`docs/roadmap.md`](docs/roadmap.md).
