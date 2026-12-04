"""Generate notebooks/kaggle_cuda_t4.ipynb: build and run the CUDA kernels on a Kaggle T4.

Embeds the sources with %%writefile, so Kaggle needs no access to this repo.
Steps (pick any subset on the command line, in this order):
  attention  bench_attention: dense decode kernels v0-v10, random data
  sparse     bench_sparse: v11 Quest-style sparse reads vs dense v10, random data
  gemv       bench_gemv: the matmul kernels
  real       dump real Qwen3-4B K/V + needle test, then both attention benches on it
  baselines  PyTorch SDPA / cuBLAS / FlashInfer / vLLM on the same shapes
`real` and `baselines` need Internet on (model download, pip installs); the
others don't (nvcc ships with Kaggle's GPU image).
  make kaggle-cuda-notebook                                  # attention sparse gemv
  python notebooks/build_kaggle_cuda.py attention sparse real baselines
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_cuda_t4.ipynb"
FILES = ["kernels/common/gemv_ref.hpp", "kernels/common/attention_ref.hpp", "kernels/cuda/common.cuh",
         "kernels/cuda/gemv_kernels.cuh", "kernels/cuda/bench_gemv.cu",
         "kernels/cuda/attention_kernels.cuh", "kernels/cuda/attention_tc.cuh", "kernels/cuda/attention_sparse.cuh",
         "kernels/common/sparse_ref.hpp", "kernels/common/kv_file.hpp",
         "kernels/cuda/bench_attention.cu", "kernels/cuda/bench_sparse.cu",
         "notebooks/dump_qwen3_kv.py", "notebooks/baselines_attention.py"]
BENCHES = {  # compiled bench -> results file on random data
    "attention": "results/attention-cuda-T4.md",
    "sparse": "results/attention-sparse-T4.md",
    "gemv": "results/kernels-cuda-T4.md",
}
STEPS = ("attention", "sparse", "gemv", "real", "baselines")
DEFAULT = ("attention", "sparse", "gemv")
KV_DIR = "/tmp/kv"  # on the Kaggle machine; ~70 MB per layer, kept out of the notebook's output


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def show(path):
    # a missing file (a step failed) must not raise: Kaggle stops the whole run at the first error
    return code(f"import os\nfrom IPython.display import Markdown, display\n"
                f"display(Markdown(open('{path}').read())) if os.path.exists('{path}') else print('missing {path}')")


def compile_cells(b):
    return [
        code(f"!{{nvcc}} -O3 -std=c++17 -arch=sm_75 -lineinfo -Xptxas -warn-spills -Ikernels/common "
             f"kernels/cuda/bench_{b}.cu -o kernels/build/bench_{b}"),
        code(f"# registers per thread (T4: 64 or fewer keeps 4 blocks of 256 threads per SM)\n"
             f"!cuobjdump --dump-resource-usage kernels/build/bench_{b} | grep -A1 -E 'attn_(tile|v9|v10)|quest_' "
             f"| grep -oE 'Function [^:]+|REG:[0-9]+' | paste - - | c++filt | head -40"),
    ]


def build(steps=DEFAULT):
    internet = "real" in steps or "baselines" in steps
    cells = [
        md("""
# inferlab: CUDA decode kernels on a T4

Builds and runs the benchmarks, each kernel checked against a CPU reference and
timed against the T4's measured memory-bandwidth ceiling:
- `bench_attention`: decode attention, fp16 and int8 KV cache (Qwen3-4B heads)
- `bench_gemv`: fp16, 4-bit and int8 matmuls on Qwen3-4B's layer shapes

- `bench_sparse`: v11 sparse (Quest-style) decode attention against dense v10
- real Qwen3-4B K/V: kernel error and attention mass kept on real attention, plus a
  needle test of each approximation inside the model
- baselines: PyTorch SDPA, cuBLAS, FlashInfer, vLLM on the same shapes

**Session options:** Accelerator **GPU T4 x1** is enough. Internet """
           + ("**on** (model download, pip installs)." if internet else "not needed.") + """
"""),
        code('''
import shutil, subprocess
assert shutil.which("nvidia-smi"), "no GPU: Session options -> Accelerator -> GPU T4"
nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
print(subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.memory", "--format=csv"],
                     capture_output=True, text=True).stdout)
'''),
    ]
    for f in FILES:
        dest = "/kaggle/working/" + f
        cells.append(code(f"import os; os.makedirs(os.path.dirname('{dest}'), exist_ok=True)"))
        cells.append(code(f"%%writefile {dest}\n" + (ROOT / f).read_text()))
    cells += [
        code("%cd /kaggle/working\n!mkdir -p kernels/build results"),
    ]
    built = set()
    for step in steps:
        if step in BENCHES:
            out = BENCHES[step]
            cells += [md(f"## `bench_{step}`"), *compile_cells(step),
                      code(f"!./kernels/build/bench_{step} --md {out}"), show(out)]
            built.add(step)
        elif step == "real":
            cells.append(md("## Real Qwen3-4B K/V\nDumps one decode step's Q and K/V for 5 layers of a "
                            "16K-token prompt, runs the needle test, then both attention benches on the dumps."))
            for b in ("attention", "sparse"):
                if b not in built:
                    cells += compile_cells(b)
                    built.add(b)
            cells += [
                code('!pip install -q -U "transformers>=4.51" 2>&1 | tail -2'),
                code(f"!python notebooks/dump_qwen3_kv.py --out {KV_DIR} --md results/attention-accuracy-T4.md"),
                show("results/attention-accuracy-T4.md"),
                # no dumps (the step above failed) = skip: with no --kv-file the benches run random shapes
                code(f"!ls {KV_DIR}/*.kvd >/dev/null 2>&1 && ./kernels/build/bench_attention "
                     f"$(ls {KV_DIR}/*.kvd | sed 's/^/--kv-file /') --md results/attention-real-T4.md"),
                show("results/attention-real-T4.md"),
                code(f"!ls {KV_DIR}/*.kvd >/dev/null 2>&1 && ./kernels/build/bench_sparse "
                     f"$(ls {KV_DIR}/*.kvd | sed 's/^/--kv-file /') --md results/attention-sparse-real-T4.md"),
                show("results/attention-sparse-real-T4.md"),
            ]
        elif step == "baselines":
            cells += [
                md("## Baselines\nFirst with the image's PyTorch only; then again after installing "
                   "FlashInfer and vLLM (installs can fail or swap torch, so the first table is kept unless "
                   "the second run finishes)."),
                code("!python notebooks/baselines_attention.py --md results/attention-baselines-T4.md"),
                code("!pip install -q vllm flashinfer-python 2>&1 | tail -3"),
                # FlashInfer JIT-links -lcuda: the toolkit's stub library satisfies the linker
                code("!LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH python notebooks/baselines_attention.py "
                     "--md /tmp/baselines.md && cp /tmp/baselines.md results/attention-baselines-T4.md"),
                show("results/attention-baselines-T4.md"),
            ]
        else:
            raise SystemExit(f"unknown step {step}; choose from {STEPS}")
    cells.append(md("Download `results/` from the Output tab into the repo's `results/`."))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": internet, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    nb = build(tuple(sys.argv[1:]) or DEFAULT)
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(nb['cells'])} cells)")
