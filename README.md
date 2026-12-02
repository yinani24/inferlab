# inferlab

Measure LLM serving performance, change one thing, measure again.
Runs locally on Apple Silicon (MLX) and on rented GPUs (Modal, per-second billing)
with vLLM and SGLang. Every experiment is one entry in `configs/variants.toml`.

## Quick start

```bash
make setup        # venv + package + MLX + Modal client + pytest
make test         # unit tests, no GPU needed
make local        # benchmark bf16 / 8-bit / 4-bit on this Mac
make modal-login  # one-time, opens browser
make cloud VARIANTS=bf16,fp8,fp8_kv GPU=H100
make compare      # table of every result in results/
```

## C++ kernels

[`kernels/`](kernels/README.md): decode attention written in C++ (CPU reference)
and Metal (GPU), optimized step by step from 6 GB/s to ~104 GB/s on an M4,
about 95%+ of the measured memory-bandwidth ceiling.

```bash
make kernels-test && make kernels-bench
```

## Free GPUs: Kaggle notebook

[`notebooks/kaggle_vllm_t4.ipynb`](notebooks/kaggle_vllm_t4.ipynb) serves Qwen3-4B
with vLLM on Kaggle's free T4s (no credit card) and benchmarks: fp16 on one T4,
tensor parallel across two T4s, n-gram speculative decoding, 4-bit AWQ.

1. kaggle.com → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the `.ipynb`
2. *Session options*: Accelerator **GPU T4 x2**, Internet **On** (phone-verified account)
3. *Run All*; download `results/` from the Output tab

The notebook embeds the benchmark code, so Kaggle never needs access to this repo.
After changing `bench.py`, run `make kaggle-notebook` to refresh it.

## Serve a model on Modal

A live OpenAI-compatible endpoint, built from any `[cloud]` variant:

```bash
make keygen                        # once: random API key into .env (gitignored)
make serve VARIANT=fp8             # dev: temporary URL, stops on Ctrl-C
make deploy VARIANT=fp8            # persistent URL, scales to zero after 5 idle minutes
make chat URL=https://<your-app>.modal.run
make bench-remote URL=https://<your-app>.modal.run VARIANT=fp8
make stop VARIANT=fp8              # remove the deployed endpoint
```

Safety defaults in `src/inferlab/modal_serve.py`: API key required on every
request (Modal URLs are public), at most one GPU container, GPU released after
5 idle minutes. The first request after idle pays a cold start (container
start + weight load, minutes for an 8B model).

`bench-remote` runs from your machine, so TTFT includes internet round trips.
For clean engine numbers use `make cloud`, which benchmarks inside the GPU container.

## Layout

```
configs/variants.toml     experiments: engine + flags (cloud) or bit width (local)
src/inferlab/
  bench.py                load generator: TTFT, TPOT, tok/s across concurrency levels
  server.py               start engine subprocess, wait for /v1/models, always stop it
  config.py               load variants, build vLLM / SGLang commands
  local.py                Mac runner: download, quantize, serve with mlx_lm, bench
  modal_app.py            GPU runner: engine + bench inside one Modal container
  modal_serve.py          live endpoint: engine behind a public URL + API key
  compare.py              side-by-side table
tests/                    timing math vs a fake server; every variant builds
kernels/                  C++ reference + Metal decode-attention kernels
results/                  JSON per run: <device>-<variant>-<workload>.json
```

## Workloads

| `--workload` | What it sends | Use it to test |
|---|---|---|
| `chat` | unique ~600-token prompts | baseline throughput and latency |
| `repeat` | "rewrite this code" tasks | n-gram speculative decoding |
| `shared` | ~1500-word shared system prompt + unique question | prefix caching / RadixAttention |

## Results so far: Qwen3-1.7B on Apple M4 (16 GB, ~120 GB/s)

| Variant | Size | TPOT, 1 user | TTFT, 1 user |
|---|---|---|---|
| bf16 | 3.2 GB | ~41 ms | ~590 ms |
| 8-bit | 1.7 GB | ~21 ms | ~570 ms |
| 4-bit | 0.93 GB | ~12 ms | ~550 ms |

- Single-user decode reads weights at ~80 GB/s in every variant (~67% of peak):
  memory-bound, so halving bytes halves time per token.
- TTFT doesn't improve: prefill is compute-bound and weight-only quantization
  still does 16-bit math.
- At 16 concurrent users results vary ±25% between runs; repeat before concluding.

## Results: Qwen3-4B on Kaggle T4 (16 GB, 320 GB/s, vLLM 0.34, fp16)

Roofline floor for one decode step: 8 GB of weights / 320 GB/s = **25 ms/token**.

| Variant | TPOT, 1 user | tok/s, 64 users (per GPU) | TTFT p50, 64 users |
|---|---|---|---|
| fp16, 1 T4 | 37 ms (67% of peak bandwidth) | 222 | 10.0 s |
| fp16, 2 T4 tensor parallel | 22 ms (1.69x faster) | 235 | 2.1 s |
| AWQ 4-bit, 1 T4 | 16 ms (2.35x faster) | 292 | 4.2 s |

- 1 T4 decodes at ~215 GB/s, 67% of peak: the same fraction as the M4.
- Tensor parallel gives 1.69x, not 2x: the T4s have no peer-to-peer link, so
  every layer's all-reduce goes through PCIe via NCCL. Its bigger win is memory:
  one T4 fits only 30,720 tokens of KV cache, so at 64 users requests queue
  (TTFT 10 s); two T4s hold twice as much.
- AWQ's 2.35x at 1 user shrinks to 1.3x at 64 users: with many users each step
  is less about reading weights and more about compute and KV-cache reads.
- n-gram speculative decoding: no gain (1.06x at 1 user, 0.77x at 8). vLLM
  logged a 2-3% draft acceptance rate. Likely cause: Qwen3 answers in thinking
  mode first, so its output doesn't copy the prompt. Rerun with thinking off.

`results/T4-frontier.png` plots throughput per GPU against speed per user.

## Not yet verified

`modal_app.py` and `modal_serve.py` import and build their commands (tests cover
this), but haven't run on a GPU yet. vLLM and SGLang are unpinned, so a flag may need adjusting on the
first run.
