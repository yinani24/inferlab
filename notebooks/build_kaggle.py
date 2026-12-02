"""Generate notebooks/kaggle_vllm_t4.ipynb: serve + benchmark vLLM on Kaggle's free T4 GPUs.

The notebook is self-contained: it embeds src/inferlab/bench.py and compare.py
with %%writefile, so Kaggle needs no access to this (private) repo.
Re-run after changing the benchmark:  python notebooks/build_kaggle.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_vllm_t4.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


bench_src = (ROOT / "src/inferlab/bench.py").read_text()
compare_src = (ROOT / "src/inferlab/compare.py").read_text()

cells = [
    md("""
# inferlab on Kaggle: serve an LLM with vLLM on free T4 GPUs

Serves **Qwen3-4B** with vLLM, benchmarks it (time to first token, time per output
token, tokens/s across concurrency levels), then changes one thing at a time.

**Before running** (right-hand panel, *Session options*):
1. **Accelerator: GPU T4 x2**
2. **Internet: On** (needs a phone-verified Kaggle account)

Then *Run All*. Each variant takes ~5-10 minutes (mostly model load).
Results land in `/kaggle/working/results/` (Output tab, downloadable).

T4 facts for reading the numbers: 16 GB memory, **320 GB/s**, 65 TFLOPS fp16,
no bf16 and no fp8, so the model runs in fp16. The two T4s are linked by PCIe,
not NVLink, so tensor parallelism pays a real communication cost.
"""),
    code('''
# Fail fast: without a GPU and internet nothing below can work.
import shutil, subprocess, urllib.request
problems = []
if not shutil.which("nvidia-smi"):
    problems.append("no GPU: Session options -> Accelerator -> GPU T4 x2")
try:
    urllib.request.urlopen("https://pypi.org/simple/vllm/", timeout=10)
except Exception:
    problems.append("no internet: Session options -> Internet -> On")
if problems:
    raise SystemExit("Not ready:\\n- " + "\\n- ".join(problems) +
                     "\\nBoth need a phone-verified Kaggle account (Settings -> Phone verification).")
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)
'''),
    md("## 1. Install vLLM (~3-5 min)"),
    code("!pip install -q vllm httpx 2>&1 | tail -3\n!python -c \"import vllm; print('vLLM', vllm.__version__)\""),
    md("## 2. Benchmark code (same as `src/inferlab/bench.py` in the repo)"),
    code("%%writefile /kaggle/working/bench.py\n" + bench_src),
    code("%%writefile /kaggle/working/compare.py\n" + compare_src),
    md("## 3. Helper: start vLLM, benchmark it, stop it"),
    code('''
import os, pathlib, signal, subprocess, sys, time, urllib.request

WORK = pathlib.Path("/kaggle/working")
RESULTS = WORK / "results"
RESULTS.mkdir(exist_ok=True)
PORT = 8000
MODEL = "Qwen/Qwen3-4B"


def wait_ready(proc, log, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            print(pathlib.Path(log).read_text()[-4000:])
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; log above")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM not ready")


def run_variant(name, extra_args=(), model=MODEL, workload="chat",
                concurrency="1,8,32,64", max_tokens=256):
    """Start vLLM with extra_args, run bench.py against it, always shut it down."""
    log = WORK / f"vllm-{name}.log"
    cmd = ["vllm", "serve", model, "--port", str(PORT), "--dtype", "half",
           "--max-model-len", "4096", "--gpu-memory-utilization", "0.90", *extra_args]
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        print(f"ready in {wait_ready(proc, log):.0f}s", flush=True)
        out = RESULTS / f"T4-{name}-{workload}.json"
        # bench runs as its own process: Jupyter already owns an asyncio loop
        subprocess.run([sys.executable, str(WORK / "bench.py"), "--url", f"http://127.0.0.1:{PORT}",
                        "--model", model, "--label", name, "--workload", workload,
                        "--concurrency", concurrency, "--max-tokens", str(max_tokens),
                        "--out", str(out)], check=True)
        return out
    finally:
        os.killpg(proc.pid, signal.SIGTERM)  # vLLM spawns workers: stop the whole group
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(5)  # give the GPUs time to free memory
'''),
    md("""
## 4. Baseline: Qwen3-4B fp16 on one T4

8 GB of weights on a 320 GB/s GPU, so the floor for one decode step is
8 GB / 320 GB/s = **25 ms per token** at batch 1. Compare with TPOT p50 at concurrency 1.
"""),
    code('run_variant("fp16_tp1")'),
    md("""
## 5. Tensor parallelism: split the model across both T4s

Each GPU reads half the weights per step, so batch-1 decode could approach 2x faster,
but every layer now ends with an all-reduce over PCIe. Watch whether TPOT improves
and whether tokens/s **per GPU** goes up or down.
"""),
    code('run_variant("fp16_tp2", ["--tensor-parallel-size", "2"])'),
    md("""
## 6. Speculative decoding (n-gram) on a repetitive workload

Guesses the next 4 tokens by copying from the prompt, verifies them in one step.
Helps when output repeats the input (code edits, summaries quoting text).
"""),
    code('''
run_variant("fp16_tp1", workload="repeat", concurrency="1,8")
run_variant("ngram_tp1", ["--speculative-config",
            '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'],
            workload="repeat", concurrency="1,8")
'''),
    md("""
## 7. Optional: 4-bit AWQ weights

Quarter of the fp16 bytes. Skip this cell if the AWQ checkpoint or kernels are
unavailable for T4 in your vLLM version; the error is printed, other results stay.
"""),
    code('''
try:
    run_variant("awq_tp1", ["--quantization", "awq"], model="Qwen/Qwen3-4B-AWQ")
except Exception as e:
    print("AWQ variant failed:", e)
'''),
    md("## 8. Compare"),
    code('''
import glob
sys.path.insert(0, str(WORK))
import compare
compare.main(sorted(glob.glob(str(RESULTS / "T4-*-chat.json"))))
compare.main(sorted(glob.glob(str(RESULTS / "T4-*-repeat.json"))))
'''),
    md("""
### Throughput vs interactivity

Each point is one concurrency level. Up = more total tokens per GPU (cheaper);
right = faster for each user. Tensor-parallel runs are divided by 2 GPUs.
"""),
    code('''
import json
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4.5))
for path in sorted(glob.glob(str(RESULTS / "T4-*-chat.json"))):
    run = json.load(open(path))
    gpus = 2 if "tp2" in run["label"] else 1
    xs = [r["per_user_tok_s"] for r in run["rows"]]
    ys = [r["output_tok_s"] / gpus for r in run["rows"]]
    ax.plot(xs, ys, marker="o", linewidth=2, label=run["label"])
    for r, x, y in zip(run["rows"], xs, ys):
        ax.annotate(str(r["concurrency"]), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_xlabel("tokens/s per user (interactivity)")
ax.set_ylabel("output tokens/s per GPU")
ax.set_title("Qwen3-4B on Kaggle T4 (labels = concurrent users)")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS / "frontier.png", dpi=150)
plt.show()
'''),
    md("""
## Bring results home

Download `/kaggle/working/results/` from the Output tab and copy the JSON files
into the repo's `results/` folder; `make compare` shows them next to the M4 runs.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")
