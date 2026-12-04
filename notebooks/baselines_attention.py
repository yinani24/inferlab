"""Decode attention as the libraries people actually deploy do it, on the same GPU
and shapes as kernels/cuda/bench_attention.cu, so our kernels have a fair yardstick.

Each baseline is optional: if its library is missing or its API changed, the row
says why and the rest still run. All read an fp16 KV cache (the T4 has no fp8;
none of these offer the int8 cache our v5+ kernels use).

  torch-sdpa-gqa      F.scaled_dot_product_attention(..., enable_gqa=True)
  torch-sdpa-repeat   repeat_kv then SDPA: what Hugging Face transformers does
  torch-matmul        q @ K^T, softmax, @ V with the GQA group folded into the
                      matmul (cuBLAS; no copy of K/V)
  flashinfer          BatchDecodeWithPagedKVCacheWrapper (pages of 16 tokens)
  vllm-triton         vLLM's Triton unified_attention, its attention kernel on
                      GPUs without FlashAttention such as the T4 (vLLM 0.1x+
                      removed the old CUDA paged_attention_v1/v2)

Usage:
  python notebooks/baselines_attention.py --md results/attention-baselines-T4.md
"""
import argparse
import math
import traceback

import torch
import torch.nn.functional as F

HQ, HKV, D, PAGE = 32, 8, 128, 16


def timed(fn, iters=20):
    """Best of 3 rounds of `iters` launches, in microseconds (as bench_attention)."""
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = math.inf
    for _ in range(3):
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        e1.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1e3 / iters)
    return best


def ceiling_gbs():
    """Read bandwidth of a 256 MB reduction: what a memory-bound kernel can hope for."""
    x = torch.ones(128 << 20, dtype=torch.float16, device="cuda")
    us = timed(lambda: x.sum(dtype=torch.float32))
    return x.numel() * 2 / (us * 1e-6) / 1e9


def reference(q, k, v):
    """Exact fp32 attention. q [B, Hq, D], k / v [B, Hkv, L, D] -> [B, Hq, D]."""
    B, _, L, _ = k.shape
    qg = q.float().view(B, HKV, HQ // HKV, D)
    s = torch.einsum("bhgd,bhld->bhgl", qg, k.float()) / math.sqrt(D)
    return torch.einsum("bhgl,bhld->bhgd", s.softmax(-1), v.float()).reshape(B, HQ, D)


# ---------------------------------------------------------------- baselines: each returns fn() -> [B, Hq, D]
def torch_sdpa_gqa(q, k, v):
    return lambda: F.scaled_dot_product_attention(q.unsqueeze(2), k, v, enable_gqa=True).squeeze(2)


def torch_sdpa_repeat(q, k, v):
    g = HQ // HKV
    return lambda: F.scaled_dot_product_attention(
        q.unsqueeze(2), k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)).squeeze(2)


def torch_matmul(q, k, v):
    B, g = q.shape[0], HQ // HKV
    qg = q.view(B, HKV, g, D)
    kt = k.transpose(-1, -2)

    def run():
        s = torch.matmul(qg, kt).float() * (1 / math.sqrt(D))   # [B, Hkv, G, L]
        return torch.matmul(s.softmax(-1).half(), v).view(B, HQ, D)
    return run


def flashinfer_decode(q, k, v):
    import flashinfer
    B, _, L, _ = k.shape
    n = L // PAGE
    # NHD pages: [B * n, 2, PAGE, Hkv, D]
    def pages(x):
        return x.view(B, HKV, n, PAGE, D).permute(0, 2, 3, 1, 4).reshape(B * n, PAGE, HKV, D)
    cache = torch.stack([pages(k), pages(v)], dim=1).contiguous()
    indptr = torch.arange(0, B * n + 1, n, dtype=torch.int32, device="cuda")
    indices = torch.arange(B * n, dtype=torch.int32, device="cuda")
    last = torch.full((B,), PAGE, dtype=torch.int32, device="cuda")
    ws = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    try:
        w.plan(indptr, indices, last, HQ, HKV, D, PAGE, q_data_type=torch.float16, kv_data_type=torch.float16)
    except TypeError:  # older API
        w.plan(indptr, indices, last, HQ, HKV, D, PAGE, data_type=torch.float16)
    return lambda: w.run(q, cache)


def vllm_triton(q, k, v):
    import importlib
    fn = None
    for mod in ("vllm.v1.attention.ops.triton_unified_attention", "vllm.attention.ops.triton_unified_attention"):
        try:
            fn = importlib.import_module(mod).unified_attention
            break
        except (ImportError, AttributeError):
            pass
    if fn is None:
        raise ImportError("vllm unified_attention not found")
    B, _, L, _ = k.shape
    n = L // PAGE
    def pages(x):  # [B * n, PAGE, Hkv, D]
        return x.view(B, HKV, n, PAGE, D).permute(0, 2, 3, 1, 4).reshape(B * n, PAGE, HKV, D).contiguous()
    kc, vc = pages(k), pages(v)
    out = torch.empty_like(q)
    i32 = dict(dtype=torch.int32, device="cuda")
    args = dict(q=q, k=kc, v=vc, out=out, cu_seqlens_q=torch.arange(B + 1, **i32), max_seqlen_q=1,
                seqused_k=torch.full((B,), L, **i32), max_seqlen_k=L, softmax_scale=1 / math.sqrt(D),
                causal=True, window_size=(-1, -1), block_table=torch.arange(B * n, **i32).view(B, n),
                softcap=0, q_descale=None, k_descale=None, v_descale=None)

    def run():
        fn(**args)
        return out
    return run


BASELINES = [
    ("torch-sdpa-gqa", "PyTorch SDPA with enable_gqa", torch_sdpa_gqa),
    ("torch-sdpa-repeat", "repeat_kv + SDPA (Hugging Face transformers' path)", torch_sdpa_repeat),
    ("torch-matmul", "cuBLAS q.K^T, softmax, P.V; GQA folded into the matmul", torch_matmul),
    ("flashinfer", "FlashInfer batch decode, paged KV (16)", flashinfer_decode),
    ("vllm-triton", "vLLM Triton unified_attention, paged KV (16)", vllm_triton),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="8,4096;1,32768;32,1024")
    ap.add_argument("--md", default="results/attention-baselines-T4.md")
    a = ap.parse_args()
    torch.manual_seed(0)
    gpu = torch.cuda.get_device_name()
    ceil = ceiling_gbs()
    print(f"{gpu}: read ceiling {ceil:.0f} GB/s, torch {torch.__version__}", flush=True)
    versions = [f"torch {torch.__version__}"]
    for mod in ("flashinfer", "vllm"):
        try:
            versions.append(f"{mod} {__import__(mod).__version__}")
        except Exception:
            versions.append(f"{mod} not installed")

    rows = []
    for shp in a.shapes.split(";"):
        B, L = map(int, shp.split(","))
        # same distributions as bench_attention: uniform, ~unit variance
        q = ((torch.rand(B, HQ, D, device="cuda") * 2 - 1) * 1.7).half()
        k = ((torch.rand(B, HKV, L, D, device="cuda") * 2 - 1) * 1.7).half()
        v = (torch.rand(B, HKV, L, D, device="cuda") * 2 - 1).half()
        ref = reference(q, k, v)
        nbytes = 2 * k.numel() * 2 + q.numel() * 4
        name = f"B={B}, L={L}"
        print(f"\n== {name}", flush=True)
        for key, idea, make in BASELINES:
            try:
                fn = make(q, k, v)
                err = (fn().float() - ref).abs().max().item()
                us = timed(fn)
                gbs = nbytes / (us * 1e-6) / 1e9
                ok = err < 5e-3
                rows.append((name, key, idea, f"{us:.1f}", f"{gbs:.0f}", f"{100 * gbs / ceil:.0f}",
                             f"{36 * us / 1e3:.2f}", f"{err:.1e}", "ok" if ok else "**FAIL**"))
                print(f"  {key:18s} {us:9.1f} us {gbs:5.0f} GB/s {100 * gbs / ceil:3.0f}% err {err:.1e}", flush=True)
            except Exception as e:  # missing library / API drift: record it, keep going
                msg = f"{type(e).__name__}: {str(e).splitlines()[0][:80] if str(e) else ''}"
                rows.append((name, key, idea, "", "", "", "", "", f"unavailable ({msg})"))
                print(f"  {key:18s} unavailable: {msg}", flush=True)
                if not isinstance(e, ImportError):
                    traceback.print_exc(limit=2)
            torch.cuda.empty_cache()

    lines = [
        f"# Decode attention baselines on {gpu}",
        "",
        f"Same shapes and fp16 cache as `attention-cuda-T4.md`; read ceiling {ceil:.0f} GB/s "
        f"(256 MB reduction). {', '.join(versions)}. `36 layers` = time x 36. `err` vs exact fp32 attention.",
        "",
        "| shape | baseline | how | us | GB/s | % ceiling | 36 layers ms | err | check |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    if a.md:
        open(a.md, "w").write(md)
        print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
