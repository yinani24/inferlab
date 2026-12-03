"""Benchmark configs/variants.toml [cloud] variants on a Modal GPU.

Each variant boots its engine inside a GPU container, benchmarks it over
localhost (no internet latency in the numbers), returns JSON, and exits.
Billing is per second while the container runs.

  modal run -m inferlab.modal_app --variants bf16,fp8,fp8_kv
  modal run -m inferlab.modal_app --variants fp8,sglang_fp8 --gpu H100
  modal run -m inferlab.modal_app --variants fp8,ngram --workload repeat
"""
import json
import subprocess

import modal

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm", "httpx")
    .env({"VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("inferlab")
)
sglang_image = (
    modal.Image.from_registry("lmsysorg/sglang:latest")
    .entrypoint([])
    .pip_install("httpx")
    .add_local_python_source("inferlab")
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLUMES = {"/root/.cache/huggingface": hf_cache}
app = modal.App("inferlab")


def _serve_and_bench(cmd, bench_args):
    from inferlab import bench, server
    try:
        with server.managed(cmd, "http://127.0.0.1:8000/v1/models") as boot_s:
            res = bench.main(["--url", "http://127.0.0.1:8000", *bench_args])
        res["boot_s"] = boot_s
        res["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()
        return res
    finally:
        hf_cache.commit()  # keep downloaded weights for the next run


@app.function(image=vllm_image, gpu="H100", timeout=3600, volumes=VOLUMES)
def run_vllm(cmd: list, bench_args: list):
    return _serve_and_bench(cmd, bench_args)


@app.function(image=sglang_image, gpu="H100", timeout=3600, volumes=VOLUMES)
def run_sglang(cmd: list, bench_args: list):
    return _serve_and_bench(cmd, bench_args)


@app.local_entrypoint()
def main(variants: str = "bf16", gpu: str = "H100", workload: str = "chat",
         concurrency: str = "", max_tokens: int = 256):
    from inferlab import compare, config
    cfg = config.load()
    cloud = cfg["cloud"]
    peak = cfg["hardware"].get(gpu, {}).get("bandwidth_gbs")
    out_dir = config.ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    written = []
    for name, v in config.pick(cloud, variants).items():  # sequential: first run fills the cache
        cmd = config.server_cmd(v["engine"], cloud["model"], cloud["max_model_len"], v["args"])
        bench_args = ["--model", cloud["model"], "--variant", name, "--device", gpu,
                      *(["--peak-gbs", str(peak)] if peak else []), "--workload", workload,
                      "--concurrency", concurrency or cloud["default_concurrency"],
                      "--max-tokens", str(max_tokens)]
        fn = run_sglang if v["engine"] == "sglang" else run_vllm
        res = fn.with_options(gpu=gpu).remote(cmd, bench_args)
        res.update(engine=v["engine"], args=v["args"], note=v.get("note", ""))
        path = out_dir / f"{gpu}-{name}-{workload}.json"
        path.write_text(json.dumps(res, indent=2))
        written.append(str(path))
        print(f"saved {path}")
    compare.main(written)
