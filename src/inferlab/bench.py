"""Serving benchmark for any OpenAI-compatible endpoint (vLLM, SGLang, mlx_lm.server).

Measures per request: TTFT, TPOT, E2E. Per concurrency level: output tok/s,
per-user tok/s, p50/p90 latencies. Sweeps concurrency to trace the
throughput-vs-interactivity frontier.

Usage:
  inferlab-bench --url http://127.0.0.1:8080 --model <name> --concurrency 1,4,16
  inferlab-bench ... --workload repeat      # favours n-gram speculative decoding
  inferlab-bench ... --workload shared      # long shared system prompt (prefix caching)

Thinking stays on (the model's default). --no-thinking sends
chat_template_kwargs.enable_thinking=false for comparison runs.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time

import httpx

WORDS = ("gpu memory bandwidth kernel tensor cache token batch decode prefill "
         "latency throughput attention matrix warp thread block register shared "
         "compute bound roofline scheduler request stream model layer weight").split()

CODE = '''def schedule(requests, budget):
    batch, used = [], 0
    for r in sorted(requests, key=lambda r: r.arrival):
        need = r.prompt_len + r.max_new
        if used + need > budget:
            break
        batch.append(r)
        used += need
    return batch
'''

SHARED_SYSTEM = ("You are a GPU performance assistant. " + " ".join(
    random.Random(0).choice(WORDS) for _ in range(1500)))


def make_messages(workload, prompt_words, rng):
    if workload == "repeat":
        return [{"role": "user", "content":
                 "Rewrite this function, renaming `budget` to `kv_budget` and adding a "
                 "docstring. Output only the full code, repeated twice.\n\n" + CODE * 3}]
    filler = " ".join(rng.choice(WORDS) for _ in range(prompt_words))
    user = f"Request {rng.random():.6f}. Summarise these notes in detail: {filler}"
    if workload == "shared":
        return [{"role": "system", "content": SHARED_SYSTEM},
                {"role": "user", "content": user}]
    return [{"role": "user", "content": user}]


async def one_request(client, url, model, messages, max_tokens, thinking=True):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking},  # vLLM, SGLang, mlx_lm
            "ignore_eos": True}  # vLLM extension: fixes output length
    t0 = time.perf_counter()
    ttft, chunks, usage_tokens = None, 0, None
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            msg = json.loads(data)
            if msg.get("usage"):
                usage_tokens = msg["usage"].get("completion_tokens")
            for ch in msg.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
    e2e = time.perf_counter() - t0
    tokens = usage_tokens or chunks
    tpot = (e2e - ttft) / max(tokens - 1, 1) if ttft else None
    return {"ttft": ttft, "tpot": tpot, "e2e": e2e, "tokens": tokens}


def auth_headers(args):
    key = getattr(args, "api_key", None) or os.environ.get("INFERLAB_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def run_level(url, model, conc, n_requests, args):
    rng = random.Random(conc)
    sem = asyncio.Semaphore(conc)
    limits = httpx.Limits(max_connections=conc + 4)
    async with httpx.AsyncClient(timeout=600, limits=limits, headers=auth_headers(args)) as client:
        async def worker():
            async with sem:
                msgs = make_messages(args.workload, args.prompt_words, rng)
                return await one_request(client, url, model, msgs, args.max_tokens,
                                         getattr(args, "thinking", True))
        t0 = time.perf_counter()
        res = await asyncio.gather(*[worker() for _ in range(n_requests)])
        wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in res)
    return {
        "concurrency": conc,
        "requests": n_requests,
        "output_tok_s": toks / wall,
        "per_user_tok_s": statistics.mean(1 / r["tpot"] for r in res if r["tpot"]),
        "ttft_p50_ms": pct([r["ttft"] for r in res], 50) * 1e3,
        "ttft_p90_ms": pct([r["ttft"] for r in res], 90) * 1e3,
        "tpot_p50_ms": pct([r["tpot"] for r in res], 50) * 1e3,
        "tpot_p90_ms": pct([r["tpot"] for r in res], 90) * 1e3,
        "e2e_p50_s": pct([r["e2e"] for r in res], 50),
        "avg_out_tokens": toks / n_requests,
    }


async def sweep(args):
    levels = [int(c) for c in args.concurrency.split(",")]
    # warm-up: compiles kernels / CUDA graphs, fills caches
    async with httpx.AsyncClient(timeout=900, headers=auth_headers(args)) as c:  # 900s: cold start
        await one_request(c, args.url, args.model,
                          make_messages(args.workload, 64, random.Random(9)), 16, args.thinking)
    out = []
    for c in levels:
        n = max(args.min_requests, 2 * c)
        row = await run_level(args.url, args.model, c, n, args)
        out.append(row)
        print(f"conc {c:>4} | {row['output_tok_s']:8.1f} tok/s total | "
              f"{row['per_user_tok_s']:6.1f} tok/s/user | TTFT p50 {row['ttft_p50_ms']:7.1f} ms | "
              f"TPOT p50 {row['tpot_p50_ms']:6.2f} ms | out {row['avg_out_tokens']:.0f}", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--api-key", default=None, help="or set INFERLAB_API_KEY")
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", default="1,4,16")
    p.add_argument("--min-requests", type=int, default=8)
    p.add_argument("--prompt-words", type=int, default=400)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--workload", choices=["chat", "repeat", "shared"], default="chat")
    p.add_argument("--no-thinking", dest="thinking", action="store_false",
                   help="ask reasoning models to answer without thinking first")
    p.add_argument("--variant", "--label", dest="variant", default="run")
    p.add_argument("--device", default=None, help="e.g. T4, M4; groups the results tables")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--peak-gbs", type=float, default=None, help="device memory bandwidth")
    p.add_argument("--weights-gb", type=float, default=None, help="weight bytes per GPU")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    args.url = args.url.rstrip("/")
    rows = asyncio.run(sweep(args))
    result = {"variant": args.variant, "device": args.device, "gpus": args.gpus,
              "model": args.model, "workload": args.workload, "max_tokens": args.max_tokens,
              "thinking": args.thinking, "peak_gbs": args.peak_gbs,
              "weights_gb": args.weights_gb, "rows": rows}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    return result


def cli():
    main()


if __name__ == "__main__":
    cli()
