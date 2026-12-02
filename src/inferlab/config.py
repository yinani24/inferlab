"""Load configs/variants.toml and turn a variant into a server command."""
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "variants.toml"
ENGINES = ("vllm", "sglang")


def load(path=CONFIG_PATH):
    with open(path, "rb") as f:
        return tomllib.load(f)


def pick(section, names):
    """Return {name: variant} for comma-separated names, failing loudly on typos."""
    variants = section["variants"]
    chosen = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in chosen if n not in variants]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; choose from {list(variants)}")
    return {n: variants[n] for n in chosen}


def server_cmd(engine, model, max_model_len, args, port=8000, host="127.0.0.1"):
    if engine == "vllm":
        return ["vllm", "serve", model, "--host", host, "--port", str(port),
                "--max-model-len", str(max_model_len),
                "--gpu-memory-utilization", "0.90", *args]
    if engine == "sglang":
        return ["python3", "-m", "sglang.launch_server", "--model-path", model,
                "--host", host, "--port", str(port),
                "--context-length", str(max_model_len),
                "--mem-fraction-static", "0.85", *args]
    raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
