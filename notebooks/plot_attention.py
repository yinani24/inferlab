"""Graphs for results/attention-summary.md, drawn from the result tables in results/.

Reads the markdown tables the CUDA benches and notebooks write, so rerunning a
bench and then this script refreshes every graph:

  .venv/bin/python notebooks/plot_attention.py      # writes results/plots/*.png

Needs matplotlib (`pip install -e '.[plots]'`).
"""
from __future__ import annotations

import re
import tomllib
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "plots"

# Reference categorical palette (light mode), validated for these three slots;
# gray for baselines / references.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, SURFACE, INK, INK2, GRID = "#9c9a92", "#fcfcfb", "#0b0b0b", "#52514e", "#e6e4dd"
LAYERS = 36  # Qwen3-4B


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "medium", "legend.frameon": False,
    })


def table(name: str) -> list[dict[str, str]]:
    """Rows of the first markdown table in results/<name>, keyed by header."""
    lines = [l for l in (RES / name).read_text().splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, (c.strip() for c in l.strip("|").split("|")))) for l in lines[2:]]


def num(s: str) -> float:
    return sum(float(x) for x in s.split("+"))  # "23.9 + 22.6" -> 46.5


def kernel_name(k: str) -> str:
    return re.sub(r"\(\d+\)$", "", k)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


# ---------------------------------------------------------------- 1. kernel by kernel
def plot_kernels() -> None:
    rows = [r for r in table("attention-cuda-T4.md") if r["shape"] == "B=1, L=32768"]
    us = {kernel_name(r["kernel"]): float(r["us"]) for r in rows}
    fp16 = ["v1_warp", "v2_gqa", "v3_split", "v4_unroll2", "v6_tile", "v7_xred", "v9_pf", "v10_tc"]
    int8 = ["v5_int8kv", "v7_xred_int8", "v8_cvt_int8", "v9_pf_int8", "v10_tc_int8"]
    names = fp16 + int8
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = range(len(names))[::-1]
    colors = [BLUE] * len(fp16) + [ORANGE] * len(int8)
    ax.barh(list(y), [us[n] for n in names], color=colors, height=0.7, edgecolor=SURFACE, linewidth=2)
    for yi, n in zip(y, names):
        ax.text(us[n] + 30, yi, f"{us[n]:,.0f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(list(y), names)
    ax.set_xlabel("us per layer (lower is better)")
    ax.set_title(f"Decode attention, 1 sequence x 32K tokens, Tesla T4 (v0: {us['v0_naive']:,.0f} us, off scale)",
                 loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["fp16 KV cache", "int8 KV cache"], loc="lower right")
    save(fig, "attention-kernels-T4.png")


# ---------------------------------------------------------------- 2. vs libraries
def plot_baselines() -> None:
    base = table("attention-baselines-T4.md")
    ours = table("attention-cuda-T4.md")
    shapes = ["B=1, L=32768", "B=8, L=4096", "B=32, L=1024"]
    pick = [("torch-sdpa-gqa", "PyTorch SDPA", GRAY), ("torch-matmul", "cuBLAS matmul", GRAY),
            ("vllm-triton", "vLLM Triton kernel", GRAY), ("v10_tc", "ours: v10 fp16", BLUE),
            ("v10_tc_int8", "ours: v10 int8", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, shp in zip(axes, shapes):
        ms = {r["baseline"]: float(r["us"]) * LAYERS / 1e3 for r in base if r["shape"] == shp and r["us"]}
        ms |= {kernel_name(r["kernel"]): float(r["us"]) * LAYERS / 1e3 for r in ours if r["shape"] == shp}
        y = list(range(len(pick)))[::-1]
        vals = [ms[k] for k, _, _ in pick]
        ax.barh(y, vals, color=[c for _, _, c in pick], height=0.7, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v * 1.08, yi, f"{v:.1f}", va="center", fontsize=9, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(5, 1000)
        ax.set_title(shp.replace("B=", "").replace(", L=", " seq x ") + " tokens", loc="left", fontsize=11)
        ax.set_xlabel("ms per decode step, 36 layers (log)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(range(len(pick)))[::-1], [n for _, n, _ in pick])
    fig.suptitle("Our kernels vs library attention on the same T4, same shapes (random K/V)", x=0.01, ha="left", y=1.04)
    save(fig, "attention-vs-baselines-T4.png")


# ---------------------------------------------------------------- sparse rows, averaged over the real layers
def sparse_real() -> dict[tuple[str, str, int], dict[str, float]]:
    agg: dict[tuple, list] = defaultdict(list)
    for r in table("attention-sparse-real-T4.md"):
        agg[(r["cache"], r["policy"], int(r["budget"].split()[0]))].append(r)
    out = {}
    for k, rs in agg.items():
        m = lambda col: sum(num(r[col]) for r in rs) / len(rs)  # noqa: E731
        ss = [r["score + select"].split("+") for r in rs]  # "score + select" holds "23.9 + 22.6"
        out[k] = {
            "dense": m("dense us"), "two": m("2 kernels us"), "stats": m("2k stats us"), "fused": m("fused us"),
            "score": sum(float(a) for a, _ in ss) / len(rs), "select": sum(float(b) for _, b in ss) / len(rs),
            "ss": m("score + select"), "ss_stats": m("score + select (stats)"), "ss_fused": m("s+s fused"),
            "attend": m("attend"),
            "mass": sum(float(r["mass kept"].split("/")[0]) for r in rs) / len(rs),
            "worst": sum(float(r["mass kept"].split("/")[1]) for r in rs) / len(rs),
        }
    return out


# ---------------------------------------------------------------- 3. where the sparse step's time goes
def plot_sparse_breakdown(sp) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, cache in zip(axes, ["fp16", "int8"]):
        labels, segs = ["dense v10"], [(0, 0, sp[(cache, "v2", 1024)]["dense"])]
        for b in (4096, 2048, 1024):
            s = sp[(cache, "v2", b)]
            labels.append(f"sparse v2, {b} tokens")
            segs.append((s["score"], s["select"], s["attend"]))
        y = list(range(len(labels)))[::-1]
        left = [0.0] * len(labels)
        for i, (name, color) in enumerate([("score pages", BLUE), ("select top-k", ORANGE), ("attend", AQUA)]):
            w = [seg[i] for seg in segs]
            if i == 2:
                colors = [GRAY] + [AQUA] * (len(labels) - 1)
            else:
                colors = [color] * len(labels)
            ax.barh(y, w, left=left, color=colors, height=0.7, edgecolor=SURFACE, linewidth=2,
                    label=name if i < 2 else None)
            left = [l + x for l, x in zip(left, w)]
        for yi, total in zip(y, left):
            ax.text(total + 4, yi, f"{total:.0f} us", va="center", fontsize=9, color=INK2)
        if cache == "fp16":
            ax.set_yticks(y, labels)
        ax.set_title(f"{cache} KV cache", loc="left", fontsize=11)
        ax.set_xlabel("us per layer")
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, AQUA, GRAY)]
    axes[1].legend(handles, ["score pages", "select top-k", "attend (selected pages)", "attend (whole cache)"],
                   loc="lower right", fontsize=9)
    axes[1].set_xlim(0, 320)
    fig.suptitle("One decode step of one layer: real Qwen3-4B K/V, 1 seq x 16K tokens (mean of 5 layers)",
                 x=0.01, ha="left", y=1.04)
    save(fig, "sparse-step-breakdown-T4.png")


# ---------------------------------------------------------------- 4. what the sparsity costs in accuracy
def plot_sparse_accuracy(sp) -> None:
    budgets = [1024, 2048, 4096]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, key, title in zip(axes, ["mass", "worst"], ["mean over query heads", "worst query head"]):
        for pol, color, marker, name in [("v1", ORANGE, "s", "v1: raw bound"),
                                         ("v2", BLUE, "o", "v2: softmax share + sink/recent")]:
            vals = [sp[("fp16", pol, b)][key] for b in budgets]
            ax.plot(budgets, vals, color=color, marker=marker, markersize=8, linewidth=2, label=name)
            if key == "worst":  # the two mean lines end too close together to label
                ax.text(budgets[-1] * 1.05, vals[-1], f"{vals[-1]:.2f}", va="center", fontsize=9, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [f"{b}\n({100 * b / 16384:.0f}%)" for b in budgets])
        ax.set_xlim(850, 5600)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("tokens read (share of the 16K cache)")
    axes[0].set_ylabel("softmax weight kept")
    axes[0].legend(loc="lower right")
    fig.suptitle("Share of dense attention's softmax weight inside the selected pages "
                 "(real Qwen3-4B K/V, mean of 5 layers)", x=0.01, ha="left", y=1.04)
    save(fig, "sparse-accuracy-T4.png")


# ---------------------------------------------------------------- 5. fused / stats experiments
def plot_experiments(sp) -> None:
    pols = ["v1", "v2"]
    ways = [("ss", "2 kernels", BLUE), ("ss_stats", "2 kernels + stats (run 11)", AQUA),
            ("ss_fused", "fused (run 10)", ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    h = 0.26
    for i, (key, name, color) in enumerate(ways):
        ys = [len(pols) - 1 - j + (1 - i) * h for j in range(len(pols))]
        vals = [sp[("fp16", p, 1024)][key] for p in pols]
        ax.barh(ys, vals, height=h, color=color, edgecolor=SURFACE, linewidth=2, label=name)
        for yy, v in zip(ys, vals):
            ax.text(v + 0.8, yy, f"{v:.1f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(pols))[::-1], [f"policy {p}" for p in pols])
    ax.set_xlabel("score + select, us per layer (lower is better)")
    ax.set_xlim(0, 72)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9)
    ax.set_title("Two attempts to shrink the fixed cost: neither beat two plain kernels", loc="left")
    save(fig, "sparse-experiments-T4.png")


# ---------------------------------------------------------------- 6. how other models lay out attention
# From each model's config.json on Hugging Face (fetched 2026-12-04). full = attends to
# the whole context; window = last N tokens only; linear = fixed-size state, no KV cache.
MODELS = [
    # name, full layers, window layers, linear layers, G of the full layers, head dim, note
    ("Qwen3-4B (ours)", 36, 0, 0, 4, 128, ""),
    ("Llama 3.2 3B", 28, 0, 0, 3, 128, ""),
    ("Gemma 3 4B", 5, 29, 0, 2, 256, "window 1024"),
    ("gpt-oss-20b", 12, 12, 0, 8, 64, "window 128"),
    ("Qwen3-Next-80B", 12, 0, 36, 8, 256, ""),
    ("Inkling", 11, 55, 0, 8, 128, "window 512"),
    ("Inkling-Small", 7, 35, 0, 4, 128, "window 512"),
    ("Inkling-2-Small", 8, 40, 0, 6, 128, "window 1024"),
    ("Inkling-2-Mini", 4, 20, 0, 3, 128, "window 1024, layers 6-17 x3"),
]


def plot_models() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = list(range(len(MODELS)))[::-1]
    for yi, (name, full, win, lin, g, d, note) in zip(y, MODELS):
        left = 0
        for n, color in ((full, BLUE), (win, AQUA), (lin, ORANGE)):
            if n:
                ax.barh(yi, n, left=left, color=color, height=0.7, edgecolor=SURFACE, linewidth=2)
                left += n
        txt = f"full layers: G={g}, head dim {d}" + (f"; {note}" if note else "")
        ax.text(left + 1, yi, txt, va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [m[0] for m in MODELS])
    ax.set_xlim(0, 115)
    ax.set_xlabel("layers")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA, ORANGE)]
    ax.legend(handles, ["full attention (reads the whole cache)", "sliding window", "linear attention"],
              loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=9)
    ax.set_title("Attention layout per model: our kernels matter in the full layers (G = query heads per KV head)",
                 loc="left")
    save(fig, "model-attention-layouts.png")


# ---------------------------------------------------------------- 7. against published numbers
# Published numbers are hard-coded with their source; ours are read from results/.
# Details and caveats: results/published-comparison.md.
QUEST_SPEEDUP = 7.03  # Quest, arXiv 2406.10774: self-attention, 32K context, budget 2048, RTX 4090
MARLIN_SPEEDUP, MARLIN_IDEAL = 3.9, 3.87  # github.com/IST-DASLab/marlin: 4-bit vs fp16, A10, batch 1-32
PAPER_FLOOR = [  # arXiv 2605.30571: Qwen2.5-7B, batch 1, bf16, context 2048, % of bandwidth floor
    ("L4", 81), ("L40S", 72), ("A100", 31), ("H100", 27),
]


def section_table(name: str, heading: str) -> list[dict[str, str]]:
    """Rows of the first markdown table after the line `heading` in results/<name>."""
    text = (RES / name).read_text().split(heading, 1)[1]
    lines = []
    for l in text.splitlines():
        if l.startswith("|"):
            lines.append(l)
        elif lines:
            break
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, (c.strip() for c in l.strip("|").split("|")))) for l in lines[2:]]


def ours_vs_published() -> list[tuple[str, float, str, float, str]]:
    """(row, ours % of ideal, our label, published % of ideal, published label)."""
    # Sparse: ideal = dense bytes / (page bounds + selected pages) = 32768 / (32768/16 + 2048) = 8x.
    r = next(r for r in table("attention-sparse-T4.md")
             if r["case"] == "random B=1, L=32768" and r["cache"] == "fp16"
             and r["policy"] == "v2" and r["budget"].startswith("2048"))
    ours_sp = num(r["dense us"]) / num(r["2k stats us"])
    # 4-bit matmul at 8 users: ideal = fp16 floor / w4 floor (lm_head stays fp16 in both).
    mm = {(r["format"], r["B"]): r for r in
          section_table("kernels-cuda-T4.md", "## One Qwen3-4B decode step, matmuls only")}
    ours_w4 = num(mm[("fp16", "8")]["matmul ms/step"]) / num(mm[("w4", "8")]["matmul ms/step"])
    ideal_w4 = num(mm[("fp16", "8")]["floor ms"]) / num(mm[("w4", "8")]["floor ms"])
    serve = {(r["device"], r["variant"], r["workload"]): r for r in table("README.md")}
    t4 = num(serve[("T4", "fp16_tp1", "chat")]["% of peak bandwidth"])
    l4 = dict(PAPER_FLOOR)["L4"]
    return [
        ("Sparse attention, 32K tokens,\nread 2048 (speedup / ideal 8x)",
         100 * ours_sp / 8, f"ours {ours_sp:.1f}x (T4)", 100 * QUEST_SPEEDUP / 8, f"Quest {QUEST_SPEEDUP}x (RTX 4090)"),
        ("4-bit weight matmul vs fp16\n(speedup / ideal)",
         100 * ours_w4 / ideal_w4, f"ours {ours_w4:.1f}x of {ideal_w4:.1f}x (T4, 8 users)",
         100 * min(1.0, MARLIN_SPEEDUP / MARLIN_IDEAL), f"Marlin ~{MARLIN_SPEEDUP}x of {MARLIN_IDEAL}x (A10)"),
        ("Serving decode, 1 user\n(% of bandwidth floor)",
         t4, f"ours, vLLM fp16 (T4)", l4, "arXiv 2605.30571 (L4)"),
    ]


def plot_published() -> None:
    rows = ours_vs_published()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    h = 0.36
    for i, (name, ours, ol, pub, pl) in enumerate(rows):
        y = len(rows) - 1 - i
        for dy, v, lab, color in ((h / 2, ours, ol, BLUE), (-h / 2, pub, pl, GRAY)):
            ax.barh(y + dy, v, height=h, color=color, edgecolor=SURFACE, linewidth=2)
            ax.text(v + 1, y + dy, f"{v:.0f}%  {lab}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.set_xlim(0, 160)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("% of the ideal (higher is better)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY)]
    ax.legend(handles, ["ours", "published"], loc="upper center", bbox_to_anchor=(0.3, -0.18), ncol=2,
              fontsize=9)
    ax.set_title("Against published results, each normalized to its own ideal", loc="left")
    save(fig, "published-comparison.png")


def plot_serving_floor() -> None:
    serve = table("README.md")
    ours = [(f"{r['device']} {r['variant'].replace('_tp1', '')} (ours)", num(r["% of peak bandwidth"]))
            for r in serve if r["workload"] == "chat" and r["GPUs"] == "1"]
    pub = [(f"{g} (arXiv 2605.30571)", v) for g, v in PAPER_FLOOR]
    rows = ours + pub
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = list(range(len(rows)))[::-1]
    for yi, (name, v) in zip(y, rows):
        ax.barh(yi, v, height=0.7, color=BLUE if "(ours)" in name else GRAY, edgecolor=SURFACE, linewidth=2)
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("decode time at the bandwidth floor / measured decode time, 1 user (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Bigger GPUs reach less of their floor at batch 1", loc="left")
    save(fig, "serving-floor-by-gpu.png")


# ---------------------------------------------------------------- 8. serving vs others on the same GPUs
# Decode at 1 user as % of the bandwidth floor (weight bytes read per token / peak bandwidth).
# (label, GB read per token, TPOT ms, source); details in results/serving-vs-online.md.
ONLINE_DECODE = {
    "T4": [  # 320 GB/s
        ("Qwen2.5-3B fp16, vLLM", 6.17, 44.9, "github.com/Debasish-87/quantization-benchmark"),
        ("Qwen2.5-3B GPTQ-Int4, vLLM", 2.07, 13.1, "same"),
        ("Qwen2.5-7B AWQ, vLLM", 4.48, 26.6, "github.com/zhaoqiuyang/llm-inference-on-t4"),
        ("Llama-2-7B Q4_0, llama.cpp", 3.82, 1e3 / 46.38, "llama.cpp discussion 15013"),
    ],
    "M4": [  # 120 GB/s
        ("Llama-2-7B F16, llama.cpp", 13.48, 1e3 / 7.43, "llama.cpp discussion 4167"),
        ("Llama-2-7B Q8_0, llama.cpp", 7.16, 1e3 / 13.54, "same"),
        ("Llama-2-7B Q4_0, llama.cpp", 3.82, 1e3 / 24.11, "same"),
    ],
}
OURS_NAME = {"fp16_tp1": "Qwen3-4B fp16, vLLM", "awq_tp1": "Qwen3-4B AWQ, vLLM",
             "bf16": "Qwen3-1.7B bf16, MLX", "8bit": "Qwen3-1.7B 8-bit, MLX", "4bit": "Qwen3-1.7B 4-bit, MLX"}


def plot_serving_online() -> None:
    hw = {k: v["bandwidth_gbs"] for k, v in
          tomllib.loads((ROOT / "configs/variants.toml").read_text())["hardware"].items()}
    ours = {(r["device"], r["variant"]): num(r["% of peak bandwidth"]) for r in table("README.md")
            if r["workload"] == "chat" and r["GPUs"] == "1"}
    rows = []  # (label, value, is_ours, device)
    for dev in ("T4", "M4"):
        rows += [(OURS_NAME[v], val, True, dev) for (d, v), val in ours.items() if d == dev]
        rows += [(name, 100 * gb / hw[dev] * 1e3 / tpot, False, dev) for name, gb, tpot, _ in ONLINE_DECODE[dev]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, dev in zip(axes, ("T4", "M4")):
        rs = [r for r in rows if r[3] == dev]
        y = list(range(len(rs)))[::-1]
        for yi, (name, v, mine, _) in zip(y, rs):
            ax.barh(yi, v, height=0.7, color=BLUE if mine else GRAY, edgecolor=SURFACE, linewidth=2)
            ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
        ax.set_yticks(y, [r[0] for r in rs])
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{dev} ({hw[dev]} GB/s)", loc="left", fontsize=11)
    axes[0].set_xlabel("decode at 1 user, % of the bandwidth floor")
    axes[1].set_xlabel("decode at 1 user, % of the bandwidth floor")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY)]
    fig.legend(handles, ["ours", "published, same GPU"], loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2,
               fontsize=9, frameon=False)
    fig.suptitle("Serving decode vs published runs on the same GPUs (higher is better)", x=0.01, y=1.04,
                 ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "serving-vs-online.png")


def main() -> None:
    style()
    plot_kernels()
    plot_baselines()
    sp = sparse_real()
    plot_sparse_breakdown(sp)
    plot_sparse_accuracy(sp)
    plot_experiments(sp)
    plot_models()
    plot_published()
    plot_serving_floor()
    plot_serving_online()


if __name__ == "__main__":
    main()
