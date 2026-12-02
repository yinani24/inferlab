"""Results tables: grouping, per-GPU throughput, bandwidth floor."""
import json

from inferlab import compare


def row(conc, tok_s, tpot_ms, ttft_ms=100.0):
    return {"concurrency": conc, "output_tok_s": tok_s, "per_user_tok_s": 1000 / tpot_ms,
            "ttft_p50_ms": ttft_ms, "tpot_p50_ms": tpot_ms}


def write(tmp_path, name, **run):
    p = tmp_path / name
    p.write_text(json.dumps(run))
    return str(p)


def test_bandwidth_floor():
    run = {"weights_gb": 8.0, "peak_gbs": 320, "rows": [row(1, 25, 40.0)]}
    floor_ms, pct = compare.bandwidth_use(run)
    assert floor_ms == 25.0  # 8 GB / 320 GB/s
    assert pct == 62.5       # 25 ms floor / 40 ms measured


def test_unknown_bandwidth_is_blank():
    assert compare.bandwidth_use({"rows": [row(1, 25, 40.0)]}) == (None, None)


def test_tables(tmp_path):
    paths = [
        write(tmp_path, "T4-small-chat.json", variant="small", gpus=1, weights_gb=2.0, model="m",
              workload="chat", rows=[row(1, 50, 20.0)]),
        write(tmp_path, "T4-base-chat.json", variant="base", gpus=1, weights_gb=8.0, model="m",
              workload="chat", rows=[row(1, 25, 40.0)]),
        write(tmp_path, "T4-tp2-chat.json", variant="tp2", gpus=2, weights_gb=4.0, model="m",
              workload="chat", rows=[row(1, 40, 25.0)]),
        # old format: label instead of variant, device only in the file name
        write(tmp_path, "M4-old-chat.json", label="old", model="m", workload="chat",
              rows=[row(1, 10, 100.0)]),
    ]
    text = compare.report(paths)
    assert "## T4, `chat` workload" in text and "## M4, `chat` workload" in text
    t4 = text.split("## T4, `chat` workload")[1]
    lines = [l for l in t4.splitlines() if l.startswith("| ") and "variant" not in l]
    # baseline (1 GPU, biggest weights) first; per-GPU gains are relative to it
    assert lines[0].startswith("| base | 1 | 25 | 25 |") and lines[0].endswith("1.00x |")
    assert lines[1].startswith("| small |") and lines[1].endswith("2.00x |")
    assert lines[2].startswith("| tp2 | 1 | 40 | 20 |") and lines[2].endswith("0.80x |")
