"""Generate notebooks/kaggle_vllm_t4.ipynb from the [kaggle] section of configs/variants.toml.

The notebook is self-contained: it embeds src/inferlab/bench.py and compare.py
with %%writefile and the variant commands as data, so Kaggle needs no access
to this (private) repo.  Re-run after changing the config or the benchmark:
  make kaggle-notebook
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inferlab import config  # noqa: E402

OUT = ROOT / "notebooks" / "kaggle_vllm_t4.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def variant_specs(cfg):
    """{name: spec} with the full server command for every [kaggle] variant."""
    kg = cfg["kaggle"]
    specs = {}
    for name, v in kg["variants"].items():
        model = v.get("model", kg["model"])
        specs[name] = {
            "model": model, "gpus": v["gpus"], "workloads": v["workloads"],
            "args": v["args"], "note": v.get("note", ""),
            "cmd": config.server_cmd(v["engine"], model, kg["max_model_len"],
                                     [*kg["base_args"], *v["args"]]),
        }
    return specs


def build(cfg):
    kg = cfg["kaggle"]
    specs = variant_specs(cfg)
    settings = {"DEVICE": kg["device"], "PEAK_GBS": cfg["hardware"][kg["device"]]["bandwidth_gbs"],
                "CONCURRENCY": kg["concurrency"], "VARIANTS": specs}
    bench_src = (ROOT / "src/inferlab/bench.py").read_text()
    compare_src = (ROOT / "src/inferlab/compare.py").read_text()

    cells = [
        md(f"""
# inferlab on Kaggle: serve an LLM with vLLM on free T4 GPUs

Serves **{kg['model']}** with vLLM and benchmarks it: time to first token (TTFT),
time per output token (TPOT), tokens/s across concurrency levels. Each variant
changes one thing. Generated from `configs/variants.toml` by `notebooks/build_kaggle.py`.

**Before running** (right-hand panel, *Session options*):
1. **Accelerator: GPU T4 x2**
2. **Internet: On** (needs a phone-verified Kaggle account)

Then *Run All*. Each variant takes ~5-10 minutes, mostly model load.
Results land in `/kaggle/working/results/` (Output tab).

T4 facts: 16 GB memory, **320 GB/s**, 65 TFLOPS fp16, no bf16 or fp8.
The two T4s are linked by PCIe without peer-to-peer, so splitting a model
across them pays a real communication cost.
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
        code("!pip install -q vllm httpx 2>&1 | tail -3\n"
             "!python -c \"import vllm; print('vLLM', vllm.__version__)\""),
        md("## 2. Benchmark code (same as `src/inferlab/` in the repo)"),
        code("%%writefile /kaggle/working/bench.py\n" + bench_src),
        code("%%writefile /kaggle/working/compare.py\n" + compare_src),
        md("## 3. Variants and the helper that runs one"),
        code("SETTINGS = " + json.dumps(settings, indent=1)),
        code('''
import json, os, pathlib, re, signal, subprocess, sys, time, urllib.request

WORK = pathlib.Path("/kaggle/working")
RESULTS = WORK / "results"
RESULTS.mkdir(exist_ok=True)
PORT = 8000  # config.server_cmd's default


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


def weights_gb(log):
    """Weight bytes per GPU, from vLLM's 'Model loading took X GiB' line."""
    m = re.search(r"Model loading took ([0-9.]+) GiB", pathlib.Path(log).read_text())
    return round(float(m.group(1)) * 1.073741824, 2) if m else None


def run_variant(name):
    """Start vLLM for one variant, benchmark every workload it lists, always stop it.
    A failing variant prints its error and returns, so the others still run."""
    spec = SETTINGS["VARIANTS"][name]
    log = WORK / f"vllm-{name}.log"
    print(f"== {name}: {spec['note']}\\n$", " ".join(spec["cmd"]), flush=True)
    with open(log, "w") as f:
        proc = subprocess.Popen(spec["cmd"], stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        print(f"ready in {wait_ready(proc, log):.0f}s", flush=True)
        for workload in spec["workloads"]:
            out = RESULTS / f"{SETTINGS['DEVICE']}-{name}-{workload}.json"
            # bench runs as its own process: Jupyter already owns an asyncio loop
            subprocess.run([sys.executable, str(WORK / "bench.py"),
                            "--url", f"http://127.0.0.1:{PORT}", "--model", spec["model"],
                            "--variant", name, "--device", SETTINGS["DEVICE"],
                            "--gpus", str(spec["gpus"]), "--peak-gbs", str(SETTINGS["PEAK_GBS"]),
                            "--workload", workload, "--concurrency", SETTINGS["CONCURRENCY"][workload],
                            "--max-tokens", "256", "--out", str(out)], check=True)
            res = json.loads(out.read_text())
            res.update(weights_gb=weights_gb(log), args=spec["args"], note=spec["note"])
            out.write_text(json.dumps(res, indent=2) + "\\n")
    except Exception as e:
        print(f"!! {name} failed: {e}")
    finally:
        os.killpg(proc.pid, signal.SIGTERM)  # vLLM spawns workers: stop the whole group
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(5)  # give the GPUs time to free memory
'''),
        md("## 4. Run the variants\n\nDelete a cell to skip a variant."),
    ]
    for name, spec in specs.items():
        cells.append(md(f"### `{name}` ({spec['gpus']} GPU, workloads: {', '.join(spec['workloads'])})"
                        f"\n\n{spec['note']}"))
        cells.append(code(f'run_variant("{name}")'))
    cells += [
        md("## 5. Results tables"),
        code('''
import glob
from IPython.display import Markdown, display
subprocess.run([sys.executable, str(WORK / "compare.py"), *glob.glob(str(RESULTS / "*.json")),
                "--md", str(RESULTS / "README.md")], check=True)
display(Markdown((RESULTS / "README.md").read_text()))
'''),
        md("""
### Throughput vs interactivity

Each point is one concurrency level. Up = more tokens per GPU (cheaper);
right = faster for each user. Runs on 2 GPUs are divided by 2.
"""),
        code('''
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4.5))
for path in sorted(glob.glob(str(RESULTS / "*-chat.json"))):
    run = json.load(open(path))
    xs = [r["per_user_tok_s"] for r in run["rows"]]
    ys = [r["output_tok_s"] / run["gpus"] for r in run["rows"]]
    ax.plot(xs, ys, marker="o", linewidth=2, label=run["variant"])
    for r, x, y in zip(run["rows"], xs, ys):
        ax.annotate(str(r["concurrency"]), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_xlabel("tokens/s per user (interactivity)")
ax.set_ylabel("output tokens/s per GPU")
ax.set_title(f"{SETTINGS['DEVICE']} chat workload (labels = concurrent users)")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS / "frontier.png", dpi=150)
plt.show()
'''),
        md("""
## Bring results home

Download `results/` from the Output tab, copy the JSON files into the repo's
`results/` folder, then `make results` rebuilds `results/README.md`.
"""),
    ]
    return {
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
    nb = build(config.load())
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(nb['cells'])} cells)")
