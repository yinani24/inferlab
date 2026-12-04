# inferlab: notes for agent sessions

A lab for GPU optimization of LLM inference: serving benchmarks (vLLM, SGLang,
MLX) and hand-written kernels (CUDA on a T4, Metal on an M4), each checked
against a CPU reference. The owner's goal is to learn what each part does, so
explain the why, not only the what.

Start with:
- [`docs/roadmap.md`](docs/roadmap.md): open experiments, what's next
- [`docs/workflow.md`](docs/workflow.md): the experiment loop, Kaggle runs, conventions
- [`results/attention-summary.md`](results/attention-summary.md): current state of the attention work

## Rules

- **Measure, change one thing, measure again.** New kernels are new versions
  next to the old ones. Every kernel is checked against the CPU reference before
  it is timed.
- **Record negative results** in the log and the roadmap, with the reason
  (labelled as a guess unless profiled).
- **Quote numbers from `results/` files.** Label estimates as estimates.
- **Privacy:**
  - Never commit or print personal paths, usernames or emails.
  - `notebooks/kaggle_run/` (Kaggle metadata with the username) and
    `notebooks/kaggle_out/` are gitignored. Don't print the kernel id or title.
  - Scan staged diffs before every commit (command in `docs/workflow.md`).
- **No payment details anywhere.** GPU runs use Kaggle's free T4s; no paid cloud
  GPUs (the Modal runner was removed for this reason).
- **Don't touch CI** (`.github/workflows/`) as part of an experiment.
- **Qwen3 thinking mode stays on** in benchmarks.
- **Commits:** one branch per experiment, `feat/<topic>`, PR into `main`.

## Commands

```bash
make test           # Python unit tests
make kernels-test   # C++ CPU references (no GPU)
make plots          # redraw results/plots/ from the attention tables
python notebooks/build_kaggle_cuda.py <steps>   # Kaggle notebook: attention sparse gemv real baselines
```
