"""Check the benchmark's timing math against a fake server with known delays."""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from inferlab import bench

FIRST_TOKEN_S = 0.10
PER_TOKEN_S = 0.02
N_TOKENS = 10


class FakeOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    bodies = []

    def do_POST(self):
        FakeOpenAI.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        time.sleep(FIRST_TOKEN_S)
        for i in range(N_TOKENS):
            if i:
                time.sleep(PER_TOKEN_S)
            send({"choices": [{"delta": {"content": "tok "}}]})
        send({"choices": [], "usage": {"completion_tokens": N_TOKENS}})
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture(scope="module")
def url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_single_request_timing(url):
    import httpx

    async def go():
        async with httpx.AsyncClient() as c:
            return await bench.one_request(c, url, "m", [{"role": "user", "content": "hi"}], 10)

    r = asyncio.run(go())
    assert r["tokens"] == N_TOKENS
    assert r["ttft"] == pytest.approx(FIRST_TOKEN_S, abs=0.05)
    assert r["tpot"] == pytest.approx(PER_TOKEN_S, abs=0.01)


def test_concurrency_level(url):
    args = SimpleNamespace(workload="chat", prompt_words=10, max_tokens=10)
    row = asyncio.run(bench.run_level(url, "m", conc=4, n_requests=8, args=args))
    assert row["requests"] == 8
    assert row["avg_out_tokens"] == N_TOKENS
    # fake server is concurrent, so per-user speed stays near 1 / PER_TOKEN_S
    assert row["per_user_tok_s"] == pytest.approx(1 / PER_TOKEN_S, rel=0.35)
    # 4 parallel streams, each ~0.28 s: total throughput well above a single stream
    assert row["output_tok_s"] > 2 * N_TOKENS / (FIRST_TOKEN_S + 9 * PER_TOKEN_S)


def test_percentile():
    assert bench.pct([3, 1, 2, None], 50) == 2
    assert bench.pct([], 50) is None


def test_auth_header(monkeypatch):
    monkeypatch.delenv("INFERLAB_API_KEY", raising=False)
    assert bench.auth_headers(SimpleNamespace(api_key=None)) == {}
    assert bench.auth_headers(SimpleNamespace(api_key="k")) == {"Authorization": "Bearer k"}
    monkeypatch.setenv("INFERLAB_API_KEY", "env")
    assert bench.auth_headers(SimpleNamespace()) == {"Authorization": "Bearer env"}


def test_thinking_off_by_default(url):
    import httpx

    async def go(**kw):
        async with httpx.AsyncClient() as c:
            await bench.one_request(c, url, "m", [{"role": "user", "content": "hi"}], 10, **kw)
        return FakeOpenAI.bodies[-1]["chat_template_kwargs"]["enable_thinking"]

    assert asyncio.run(go()) is False
    assert asyncio.run(go(thinking=True)) is True
