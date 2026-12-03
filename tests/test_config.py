"""Every variant in configs/variants.toml must be well-formed and buildable."""
import json

import pytest

from inferlab import config

CFG = config.load()


@pytest.mark.parametrize("name", list(CFG["cloud"]["variants"]))
def test_cloud_variant_builds_command(name):
    v = CFG["cloud"]["variants"][name]
    assert v["engine"] in config.ENGINES
    cmd = config.server_cmd(v["engine"], CFG["cloud"]["model"], CFG["cloud"]["max_model_len"], v["args"])
    assert CFG["cloud"]["model"] in cmd
    if v["args"]:
        assert cmd[-len(v["args"]):] == v["args"]


def test_speculative_config_is_valid_json():
    args = CFG["cloud"]["variants"]["ngram"]["args"]
    spec = json.loads(args[args.index("--speculative-config") + 1])
    assert spec["method"] == "ngram"


@pytest.mark.parametrize("name", list(CFG["local"]["variants"]))
def test_local_variant_bits(name):
    assert CFG["local"]["variants"][name]["bits"] in (4, 8, 16)


def test_pick_rejects_typos():
    with pytest.raises(SystemExit):
        config.pick(CFG["cloud"], "fp8,fp9")


def test_serve_command_binds_all_interfaces():
    v = CFG["cloud"]["variants"]["fp8"]
    cmd = config.server_cmd(v["engine"], CFG["cloud"]["model"], 8192, v["args"], host="0.0.0.0")
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0"


@pytest.mark.parametrize("name", list(CFG["kaggle"]["variants"]))
def test_kaggle_variant(name):
    kg = CFG["kaggle"]
    v = kg["variants"][name]
    assert v["engine"] in config.ENGINES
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
