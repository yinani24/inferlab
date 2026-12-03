"""Generate notebooks/kaggle_cuda_t4.ipynb: build and run the CUDA matmul kernels on a Kaggle T4.

Embeds kernels/common/gemv_ref.hpp and kernels/cuda/* with %%writefile, so Kaggle
needs no access to this repo. No internet needed (nvcc ships with Kaggle's GPU image).
  make kaggle-cuda-notebook
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_cuda_t4.ipynb"
FILES = ["kernels/common/gemv_ref.hpp", "kernels/cuda/gemv_kernels.cuh", "kernels/cuda/bench_gemv.cu"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def build():
    cells = [
        md("""
# inferlab: CUDA decode matmul kernels on a T4

Builds `bench_gemv` and runs it: fp16, 4-bit (W4A16) and int8 (W8A8) matrix-vector
kernels on Qwen3-4B's layer shapes, each checked against a CPU reference and timed
against the T4's measured memory-bandwidth ceiling.

**Session options:** Accelerator **GPU T4 x1** is enough. Internet not needed.
Takes ~5 minutes, mostly building the CPU references for the big `lm_head` matrix.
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
        code('''
%cd /kaggle/working
!mkdir -p kernels/build results
!{nvcc} -O3 -std=c++17 -arch=sm_75 -lineinfo -Ikernels/common kernels/cuda/bench_gemv.cu -o kernels/build/bench_gemv
'''),
        md("Run everything (batch 1, 4, 8). Add `--shapes qkv_proj,down_proj` for a quicker run."),
        code("!./kernels/build/bench_gemv --md results/kernels-cuda-T4.md"),
        code('''
from IPython.display import Markdown, display
display(Markdown(open("results/kernels-cuda-T4.md").read()))
'''),
        md("Download `results/kernels-cuda-T4.md` from the Output tab into the repo's `results/`."),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "isGpuEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    nb = build()
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(nb['cells'])} cells)")
