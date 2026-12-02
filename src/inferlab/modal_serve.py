"""Serve a model from configs/variants.toml as a live OpenAI-compatible endpoint on Modal.

  make keygen                          # once: random API key into .env (gitignored)
  make serve VARIANT=fp8               # dev mode: temporary URL, stops when you Ctrl-C
  make deploy VARIANT=fp8              # persistent URL, scales to zero when idle

Safety defaults:
  - every request needs the API key (Modal URLs are public)
  - max_containers=1: one GPU at most, no surprise scale-out bill
  - scaledown_window=300: GPU released after 5 idle minutes

The first request after idle waits for a cold start (container + weights load).
"""
import json
import os
import subprocess

import modal

from inferlab.modal_app import VOLUMES, sglang_image, vllm_image

GPU = os.environ.get("GPU", "H100")
PORT = 8000

if modal.is_local():
    from inferlab import config
    _cloud = config.load()["cloud"]
    VARIANT = os.environ.get("VARIANT", "fp8")
    _v = config.pick(_cloud, VARIANT)[VARIANT]
    CMD = config.server_cmd(_v["engine"], _cloud["model"], _cloud["max_model_len"],
                            _v["args"], port=PORT, host="0.0.0.0")
else:  # inside the container: the command was baked in at deploy time
    VARIANT = os.environ["INFERLAB_VARIANT"]
    CMD = json.loads(os.environ["INFERLAB_CMD"])

ENGINE = "vllm" if CMD[0] == "vllm" else "sglang"
app = modal.App(f"inferlab-serve-{VARIANT.replace('_', '-')}")


@app.function(
    image=vllm_image if ENGINE == "vllm" else sglang_image,
    gpu=GPU,
    volumes=VOLUMES,
    secrets=[modal.Secret.from_dotenv(__file__)],  # repo-root .env: INFERLAB_API_KEY
    env={"INFERLAB_CMD": json.dumps(CMD), "INFERLAB_VARIANT": VARIANT},
    max_containers=1,
    scaledown_window=300,
    timeout=24 * 3600,
)
@modal.concurrent(max_inputs=256)  # one container takes many requests; the engine batches them
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve():
    key = os.environ["INFERLAB_API_KEY"]
    subprocess.Popen([*CMD, "--api-key", key])
