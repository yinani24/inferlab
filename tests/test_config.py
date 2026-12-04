"""Every variant in configs/variants.toml must be well-formed and buildable."""
import json

import pytest

from inferlab import config

CFG = config.load()


def test_speculative_config_is_valid_json():
    args = CFG["kaggle"]["variants"]["ngram_tp1"]["args"]
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["method"] == "ngram"


@pytest.mark.parametrize("name", list(CFG["local"]["variants"]))
def test_local_variant_bits(name):
    assert CFG["local"]["variants"][name]["bits"] in (4, 8, 16)


def test_pick_rejects_typos():
    with pytest.raises(SystemExit):
        config.pick(CFG["local"], "8bit,9bit")


@pytest.mark.parametrize("engine", config.ENGINES)
def test_server_command(engine):
    args = ["--some-flag", "1"]
    cmd = config.server_cmd(engine, "Qwen/Qwen3-4B", 4096, args, host="0.0.0.0")
    assert "Qwen/Qwen3-4B" in cmd and "4096" in cmd
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert cmd[-len(args):] == args


@pytest.mark.parametrize("name", list(CFG["kaggle"]["variants"]))
def test_kaggle_variant(name):
    kg = CFG["kaggle"]
    v = kg["variants"][name]
    assert v["engine"] in config.ENGINES
    cmd = config.server_cmd(v["engine"], v.get("model", kg["model"]), kg["max_model_len"],
                            kg["base_args"] + v["args"])
    assert cmd[-len(v["args"]):] == v["args"] or not v["args"]
    assert v["gpus"] in (1, 2)  # Kaggle gives two T4s
    assert set(v["workloads"]) <= set(kg["concurrency"])
    assert kg["device"] in CFG["hardware"]


def test_kaggle_notebook_builds():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_kaggle", config.ROOT / "notebooks/build_kaggle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nb = mod.build(CFG)
    src = "\n".join(c["source"] for c in nb["cells"])
    for name in CFG["kaggle"]["variants"]:
        assert f'run_variant("{name}")' in src
    awq = mod.variant_specs(CFG)["awq_dp2"]["cmd"]
    assert awq[2] == "Qwen/Qwen3-4B-AWQ" and "--data-parallel-size" in awq and "half" in awq
