"""Run configs/variants.toml [local] variants on this Mac with MLX.

Downloads the base model once, quantizes each variant once, then for each
variant: start mlx_lm.server, run the benchmark, stop the server.

  inferlab-local                         # all local variants
  inferlab-local --variants bf16,4bit --concurrency 1,8
"""
import argparse
import json
import pathlib
import platform
import subprocess
import sys

from inferlab import bench, compare, config, server

BIN = pathlib.Path(sys.executable).parent  # CLI tools installed next to this Python
PORT = 8080


def device_name():
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True).stdout.strip()
        return brand.replace("Apple ", "").replace(" ", "") or platform.machine()
    except FileNotFoundError:
        return platform.machine()


def ensure_model(local, name, variant, models_dir):
    base = models_dir / f"{local['name']}-bf16"
    if not (base / "config.json").exists():
        subprocess.run([BIN / "hf", "download", local["hf_repo"], "--local-dir", base], check=True)
    if variant["bits"] == 16:
        return base
    path = models_dir / f"{local['name']}-{name}"
    if not (path / "config.json").exists():
        subprocess.run([BIN / "mlx_lm.convert", "--hf-path", base, "--mlx-path", path,
                        "-q", "--q-bits", str(variant["bits"])], check=True)
    return path


def main(argv=None):
    local = config.load()["local"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", default=",".join(local["variants"]))
    p.add_argument("--concurrency", default=local["default_concurrency"])
    p.add_argument("--workload", default="chat", choices=["chat", "repeat", "shared"])
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args(argv)

    models_dir = config.ROOT / "models"
    results_dir = config.ROOT / "results"
    logs_dir = config.ROOT / "logs"
    for d in (models_dir, results_dir, logs_dir):
        d.mkdir(exist_ok=True)
    dev = device_name()
    peak = config.load()["hardware"].get(dev, {}).get("bandwidth_gbs")
    written = []
    for name, v in config.pick(local, args.variants).items():
        model_path = ensure_model(local, name, v, models_dir)
        cmd = [str(BIN / "mlx_lm.server"), "--model", str(model_path), "--port", str(PORT)]
        out = results_dir / f"{dev}-{name}-{args.workload}.json"
        with server.managed(cmd, f"http://127.0.0.1:{PORT}/v1/models", timeout=300,
                            log_path=logs_dir / f"mlx-{name}.log"):
            print(f"== {name}: {v.get('note', '')}")
            weights_gb = sum(f.stat().st_size for f in model_path.glob("*.safetensors")) / 1e9
            bench.main(["--url", f"http://127.0.0.1:{PORT}", "--model", str(model_path),
                        "--variant", name, "--device", dev, "--weights-gb", f"{weights_gb:.2f}",
                        *(["--peak-gbs", str(peak)] if peak else []),
                        "--concurrency", args.concurrency, "--workload", args.workload,
                        "--max-tokens", str(args.max_tokens), "--out", str(out)])
        res = json.loads(out.read_text())  # record the repo id, not this machine's file path
        res["model"] = f"{local['hf_repo']} ({name})"
        out.write_text(json.dumps(res, indent=2) + "\n")
        written.append(str(out))
    compare.main(written)


if __name__ == "__main__":
    main()
