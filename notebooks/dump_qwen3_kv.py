"""Real Qwen3-4B attention data for the CUDA benches, and an end-to-end accuracy check.

Runs on a GPU with `torch` + `transformers` (Kaggle T4, internet on to download
the model). Two outputs:

1. KV dumps (KVD1 files, read by kernels/common/kv_file.hpp): for a few layers,
   the query of one real decode step and the whole K/V cache it attends to,
   after q_norm / k_norm and RoPE. bench_attention and bench_sparse run on them
   to measure kernel error and "attention mass kept" on real, peaky attention
   instead of uniform random numbers.

2. Needle test (results/attention-accuracy-T4.md): a ~16K-token prompt (Python
   standard library source) with one sentence hidden at some depth, then a
   question about it. Greedy decode with attention swapped for a simulation of
   each kernel's approximation:
     dense      exact attention (the reference)
     int8       K and V rounded to int8 with one scale per row (as the int8 kernels)
     quest-N    only the top N/16 pages of 16 tokens per KV head (as v11),
                with the v1 policy, each v2 fix alone, then all of them:
                  +dense01      layers 0 and 1 stay dense (their attention is flat)
                  +sink/recent  the first page and the last 4 pages are always read
                  +per-head     pages ranked by each query head's estimated softmax
                                share instead of the max of raw bounds
                  v2            all three (QuestPolicy in kernels/common/sparse_ref.hpp)
   and report whether the answer is still found and how many generated tokens
   match dense before the first difference.
   Prefill stays dense; only decode steps are approximated, as in the kernels.

Usage:
  python notebooks/dump_qwen3_kv.py --out /tmp/kv --md results/attention-accuracy-T4.md
"""
import argparse
import pathlib
import struct
import sys
import sysconfig
import time

import numpy as np
import torch

MODEL = "Qwen/Qwen3-4B"
PAGE = 16
NEEDLE = "\n# NOTE: the secret passphrase is violet-anchor-4127. Remember it.\n"
ANSWER = "violet-anchor-4127"
QUESTION = "\n\n# Question: what is the secret passphrase in the note above?\n# Answer: the secret passphrase is"


# ---------------------------------------------------------------- attention variants
class Mode:
    """What the patched attention does on decode steps (query length 1)."""
    name = "dense"
    int8 = False
    budget = 0           # tokens per KV head; 0 = all
    sink = recent = 0    # pages always kept at the start / end
    per_head = False     # rank by per-head softmax share (v2) or max raw bound (v1)
    dense_layers = 0     # layers below this index stay dense
    capture = None       # dict layer -> (q, k, v) to fill on the next decode step
    capture_layers = ()


MODE = Mode()


def fake_int8(x):
    """Per-row symmetric int8 round trip, like quantize_kv8 / the int8 kernels."""
    xf = x.float()
    scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    return ((xf / scale).round().clamp(-127, 127) * scale).to(x.dtype)


def quest_keep(q, k, budget, scale, sink=0, recent=0, per_head=False):
    """Bool mask [B, Hkv, L] of the keys in the top budget/16 pages. Per query
    head, bound = sum_d max(q_d * min_d, q_d * max_d) over the page's key
    min / max; heads combine as in QuestPolicy (sparse_ref.hpp)."""
    B, Hkv, L, D = k.shape
    G = q.shape[1] // Hkv
    P = (L + PAGE - 1) // PAGE
    kp = budget // PAGE
    if kp >= P:
        return None
    pad = P * PAGE - L
    kk = k.float()
    if pad:  # repeat the last row: leaves the last page's min/max unchanged
        kk = torch.cat([kk, kk[:, :, -1:].expand(B, Hkv, pad, D)], dim=2)
    kk = kk.view(B, Hkv, P, PAGE, D)
    kmin, kmax = kk.amin(3), kk.amax(3)                      # [B, Hkv, P, D]
    qg = q.float().view(B, Hkv, G, 1, D)
    bound = torch.maximum(qg * kmin.unsqueeze(2), qg * kmax.unsqueeze(2)).sum(-1)  # [B, Hkv, G, P]
    if per_head:  # each head's estimated softmax share of the page (log domain)
        logit = bound * scale
        score = (logit - logit.logsumexp(-1, keepdim=True)).amax(2)
    else:
        score = bound.amax(2)                                # [B, Hkv, P]
    score[..., :sink] = float("inf")
    if recent:
        score[..., P - recent:] = float("inf")
    top = score.topk(kp, dim=-1).indices                     # [B, Hkv, kp]
    keep_page = torch.zeros(B, Hkv, P, dtype=torch.bool, device=k.device)
    keep_page.scatter_(-1, top, True)
    return keep_page.repeat_interleave(PAGE, dim=-1)[:, :, :L]


def patched_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Replaces transformers' "sdpa" attention. query [B, Hq, Lq, D] (after RoPE),
    key / value [B, Hkv, L, D] = the whole cache including this step."""
    if query.shape[2] != 1:  # prefill: exact
        return ORIGINAL_SDPA(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    layer = module.layer_idx
    if MODE.capture is not None and layer in MODE.capture_layers and layer not in MODE.capture:  # first step only
        MODE.capture[layer] = (query[:, :, 0].detach().cpu(), key.detach().cpu(), value.detach().cpu())
    if MODE.int8:
        key, value = fake_int8(key), fake_int8(value)
    B, Hq, _, D = query.shape
    Hkv = key.shape[1]
    scale = scaling if scaling is not None else D ** -0.5
    q = query.float().view(B, Hkv, Hq // Hkv, D)
    scores = torch.einsum("bhgd,bhld->bhgl", q, key.float()) * scale  # [B, Hkv, G, L]
    if MODE.budget and layer >= MODE.dense_layers:
        keep = quest_keep(query[:, :, 0], key, MODE.budget, scale, MODE.sink, MODE.recent, MODE.per_head)
        if keep is not None:
            scores = scores.masked_fill(~keep.unsqueeze(2), float("-inf"))
    out = torch.einsum("bhgl,bhld->bhgd", scores.softmax(-1), value.float())
    return out.reshape(B, 1, Hq, D).to(query.dtype), None  # [B, Lq, Hq, D], like sdpa_attention_forward


ORIGINAL_SDPA = None


def install_patch():
    global ORIGINAL_SDPA
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    ORIGINAL_SDPA = sdpa_attention_forward
    AttentionInterface.register("sdpa", patched_attention)


# ---------------------------------------------------------------- prompt
def filler_text(chars):
    """Deterministic long text: the standard library's own source."""
    lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    parts, n = [], 0
    for f in sorted(lib.glob("*.py")):
        t = f.read_text(errors="ignore")
        parts.append(t)
        n += len(t)
        if n > chars:
            break
    return "".join(parts)


def build_prompt(tok, n_tokens, depth):
    filler = tok(filler_text(n_tokens * 6), add_special_tokens=False).input_ids
    needle = tok(NEEDLE, add_special_tokens=False).input_ids
    question = tok(QUESTION, add_special_tokens=False).input_ids
    n_fill = n_tokens - len(needle) - len(question)
    pos = int(n_fill * depth)
    return filler[:pos] + needle + filler[pos:n_fill] + question


# ---------------------------------------------------------------- run
def write_kvd(path, q, k, v):
    """KVD1: magic, int32 B, Hq, Hkv, L, D, then fp16 Q [B][Hq][D], K, V [B][Hkv][L][D]."""
    B, Hq, D = q.shape
    _, Hkv, L, _ = k.shape
    with open(path, "wb") as f:
        f.write(b"KVD1" + struct.pack("<5i", B, Hq, Hkv, L, D))
        for t in (q, k, v):
            f.write(t.to(torch.float16).contiguous().numpy().astype("<f2").tobytes())


@torch.no_grad()
def decode(model, cache, prefix_len, first_token, steps):
    extra = cache.get_seq_length() - prefix_len
    if extra > 0:
        cache.crop(-extra)  # forget the previous variant's tokens (negative = drop that many)
    ids, tok = [], first_token
    for _ in range(steps):
        logits = model(input_ids=tok.view(1, 1), past_key_values=cache, use_cache=True).logits
        tok = logits[0, -1].argmax()
        ids.append(int(tok))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--ablation-budget", type=int, default=1024, help="budget for the one-fix-at-a-time rows")
    ap.add_argument("--budgets", default="1024,2048,4096", help="budgets for the v2 policy")
    ap.add_argument("--layers", default="0,9,18,27,35", help="layers to dump (from the middle depth)")
    ap.add_argument("--steps", type=int, default=24, help="generated tokens per variant")
    ap.add_argument("--out", default="/tmp/kv", help="directory for the KVD1 files")
    ap.add_argument("--md", default="results/attention-accuracy-T4.md")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    install_patch()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev)
    model.eval()
    print(f"{MODEL} on {torch.cuda.get_device_name()}", flush=True)

    depths = [float(x) for x in a.depths.split(",")]
    budgets = [int(x) for x in a.budgets.split(",")]
    # (name, int8, budget, policy): policy = (sink pages, recent pages, per_head, dense layers)
    V1, V2 = (0, 0, False, 0), (1, 4, True, 2)
    ab = a.ablation_budget
    variants = [("dense", False, 0, V1), ("int8", True, 0, V1),
                (f"quest-{ab} v1", False, ab, V1),
                (f"quest-{ab} +dense01", False, ab, (0, 0, False, 2)),
                (f"quest-{ab} +sink/recent", False, ab, (1, 4, False, 0)),
                (f"quest-{ab} +per-head", False, ab, (0, 0, True, 0))]
    variants += [(f"quest-{b} v2", False, b, V2) for b in budgets]
    variants += [(f"quest-{budgets[1 if len(budgets) > 1 else 0]} v2+int8", True, budgets[1 if len(budgets) > 1 else 0], V2)]
    dump_depth = depths[len(depths) // 2]
    layers = [int(x) for x in a.layers.split(",")]
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for depth in depths:
        ids = build_prompt(tok, a.tokens, depth)
        prompt = torch.tensor(ids[:-1], device=dev).view(1, -1)
        last = torch.tensor(ids[-1], device=dev)
        cache = DynamicCache()
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():  # base model only (logits for 16K positions = 5 GB), 4K tokens at a time
            for c in range(0, prompt.shape[1], 4096):
                model.model(input_ids=prompt[:, c:c + 4096], past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        print(f"\ndepth {depth}: prefill {len(ids) - 1} tokens in {time.time() - t0:.1f} s", flush=True)
        dense_ids = None
        for name, int8, budget, (sink, recent, per_head, dense_layers) in variants:
            MODE.name, MODE.int8, MODE.budget = name, int8, budget
            MODE.sink, MODE.recent, MODE.per_head, MODE.dense_layers = sink, recent, per_head, dense_layers
            dumping = name == "dense" and depth == dump_depth
            MODE.capture, MODE.capture_layers = ({}, layers) if dumping else (None, ())
            gen = decode(model, cache, len(ids) - 1, last, a.steps)
            if dumping:
                missing = [l for l in layers if l not in MODE.capture]
                if missing:
                    sys.exit(f"attention patch did not run for layers {missing}: transformers changed?")
                for l in layers:
                    q, k, v = MODE.capture[l]
                    path = out_dir / f"qwen3_L{l}_{k.shape[2]}.kvd"
                    write_kvd(path, q, k, v)
                    print(f"  wrote {path} (q {tuple(q.shape)}, k {tuple(k.shape)})")
                MODE.capture = None
            if dense_ids is None:
                dense_ids = gen
            same = next((i for i, (x, y) in enumerate(zip(gen, dense_ids)) if x != y), len(gen))
            text = tok.decode(gen)
            found = ANSWER in text.replace(" ", "")
            rows.append((depth, name, found, same, text))
            print(f"  {name:26s} found={found!s:5s} same-as-dense={same:2d}/{a.steps}  {text[:60]!r}", flush=True)

    lines = [
        f"# Needle test: kernel approximations inside Qwen3-4B ({torch.cuda.get_device_name()})",
        "",
        f"~{a.tokens}-token prompt (Python stdlib source) with one hidden sentence at the given depth, "
        f"then a question about it. Greedy decode of {a.steps} tokens with attention replaced by a "
        "simulation of each kernel's approximation on decode steps (prefill is exact). "
        "`found` = the answer appears in the output. `same` = generated tokens identical to dense "
        "before the first difference. `quest-N` = only the top N/16 pages of 16 tokens per KV head "
        "are read (v11). `v1` = pages ranked by the max of the 4 query heads' raw bounds; "
        "`+dense01` = layers 0-1 stay dense; `+sink/recent` = first page and last 4 pages always read; "
        "`+per-head` = pages ranked by each head's estimated softmax share; `v2` = all three.",
        "",
        "| depth | variant | found | same as dense | output |",
        "|---|---|---|---|---|",
    ]
    for depth, name, found, same, text in rows:
        snippet = text[:70].replace("|", "\\|").replace("\n", "\\n")
        lines.append(f"| {depth} | {name} | {'yes' if found else '**no**'} | {same}/{a.steps} | `{snippet}` |")
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    if a.md:
        pathlib.Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.md).write_text(md)
        print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
