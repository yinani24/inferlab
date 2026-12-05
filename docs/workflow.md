# How we run an experiment

The rule: **measure, change one thing, measure again**, and write down what
happened, including when it didn't work. Open items live in
[`roadmap.md`](roadmap.md).

## Setup

```bash
make setup        # venv + package + MLX + pytest + matplotlib
make test         # unit tests, no GPU needed
make local        # serving benchmark: bf16 / 8-bit / 4-bit on this Mac
make results      # rebuild results/README.md from every result file
make kernels-test && make kernels-bench   # C++ CPU tests + Metal kernels (Mac)
make cuda-bench                           # CUDA kernels (NVIDIA GPU)
make plots                                # redraw results/plots/ from the result tables
```

## The loop

1. **Pick one item** from the roadmap. Write the hypothesis in one line: what
   should get faster, by roughly how much, and why.
2. **Branch:** `git switch -c feat/<topic>` from an up-to-date `main`.
3. **CPU reference first.** Any new math (a policy, a bias, a format) goes into
   `kernels/common/*_ref.hpp` with a self-test in `kernels/tests/`. The reference
   is what every GPU kernel is checked against.
   ```bash
   make kernels-test
   ```
4. **Kernel as a new version.** Add it next to the old ones (`v12_...`), not in
   place of them, so the bench shows before and after on the same run.
5. **Bench verifies, then times.** Each bench checks every kernel against the CPU
   reference before timing it and writes a markdown table to `results/`. A
   kernel that fails its check gets `**FAIL**`, not a time.
6. **Run on a GPU.** Locally if you have an NVIDIA GPU (`make cuda-attention-bench`,
   `make cuda-sparse-bench`, `make cuda-bench`), otherwise on Kaggle (below).
7. **Record:**
   - copy the new tables into `results/`;
   - add an entry to the area's log (e.g. [`attention-log.md`](attention-log.md)):
     idea, result, why (labelled as a guess if not profiled), lesson, next;
   - `make plots` if the attention tables changed, and update
     [`results/attention-summary.md`](../results/attention-summary.md) when a
     headline number moves;
   - update [`roadmap.md`](roadmap.md).
8. **PR into `main`** with the result table in the description, and the
   negative results too.

## Running on Kaggle's free T4

The notebook embeds the sources, so Kaggle needs no access to this repo.
One-time setup: `.venv/bin/pip install -e '.[kaggle]'`, plus your own Kaggle API
token (Kaggle → Settings → API) in `~/.kaggle/`, outside the repo.

```bash
python notebooks/build_kaggle_cuda.py sparse real   # pick steps: attention sparse gemv real baselines
cp notebooks/kaggle_cuda_t4.ipynb notebooks/kaggle_run/cuda/
.venv/bin/kaggle kernels push -p notebooks/kaggle_run/cuda
make kaggle-cuda-notebook                           # restore the default notebook in the repo
```

- `notebooks/kaggle_run/` holds your `kernel-metadata.json`. It has your Kaggle
  username in it, so it is gitignored; never commit or paste it. Set
  `enable_gpu: true`; set `enable_internet: true` for the `real` and `baselines`
  steps (model download, pip installs).
- Poll `kaggle kernels status`, then `kaggle kernels output -p notebooks/kaggle_out/<run>`
  (also gitignored). A run can wait in the queue for over an hour before it
  starts; once running, `real` takes ~25-35 minutes.
- The log comes back as JSON. Join its `data` fields to read it, and check for
  compile errors and `FAIL` before trusting a table.
- No CUDA on a Mac: Kaggle doubles as the compile check. CI also compiles the
  CUDA sources in an `nvidia/cuda` container (no GPU).

## Serving benchmarks on Kaggle's T4s

[`../notebooks/kaggle_vllm_t4.ipynb`](../notebooks/kaggle_vllm_t4.ipynb) serves
Qwen3-4B with vLLM on Kaggle's two free T4s (no credit card). It is generated from
the `[kaggle]` section of `configs/variants.toml`: add a variant there, then
`make kaggle-notebook`.

1. kaggle.com → *Create* → *New Notebook* → *File* → *Import Notebook* → upload the `.ipynb`
2. *Session options*: Accelerator **GPU T4 x2**, Internet **On** (phone-verified account)
3. *Run All*; download `results/` from the Output tab into this repo's `results/`
4. `make results` rebuilds the tables

### Workloads

| `--workload` | What it sends | Use it to test |
|---|---|---|
| `chat` | unique ~600-token prompts | baseline throughput and latency |
| `repeat` | "rewrite this code" tasks | n-gram speculative decoding |
| `shared` | ~1500-word shared system prompt + unique question | prefix caching / RadixAttention |

## Conventions

- **Numbers come from files.** Quote result tables, not memory. Estimates (e.g.
  TPOT projected from kernel times) are labelled as estimates.
- **Noise:** the T4's clock moves under its 70 W cap. Repeat runs differ by
  ~2-5%; treat smaller differences as ties.
- **Same-run comparisons:** compare versions within one bench run, not across
  runs.
- **Privacy:** no personal paths, usernames or emails in commits. Secrets, if any,
  live in `.env` (gitignored). Before committing:
  ```bash
  git diff --cached | grep -inE '/Users/|@[a-z0-9.-]+\.(com|ai)|kaggle\.com/'
  ```
- **Qwen3 thinking mode stays on** in serving benchmarks: it is how the model
  is used.
- **CI:** leave `.github/workflows/ci.yml` alone unless the experiment needs it.

## Where things go

| what | where |
|---|---|
| CPU references and self-tests | `kernels/common/`, `kernels/tests/` |
| CUDA kernels and benches | `kernels/cuda/` |
| Metal kernels | `kernels/metal/` |
| Notebook generators, model scripts, plotting | `notebooks/` |
| Serving benchmark harness | `src/inferlab/`, `configs/variants.toml` |
| Result tables, JSON, graphs | `results/`, `results/plots/` |
| Reasoning per experiment | `docs/*-log.md` |
| What to do next | `docs/roadmap.md` |

## Layout

```
docs/roadmap.md           open experiments; docs/workflow.md: how to run one
docs/*-log.md             reasoning per kernel version
configs/variants.toml     hardware specs + experiments per target (local, kaggle)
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
