"""Start an inference server as a subprocess, wait until it answers, stop it after."""
import contextlib
import subprocess
import time
import urllib.request


def wait_ready(proc, url, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming ready")
        try:
            urllib.request.urlopen(url, timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"server not ready after {timeout}s: {url}")


@contextlib.contextmanager
def managed(cmd, ready_url, timeout=1200, log_path=None):
    """Yields seconds-to-ready. Always terminates the server, even on error."""
    print("$", " ".join(cmd), flush=True)
    log = open(log_path, "w") if log_path else None
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT if log else None)
    try:
        yield wait_ready(proc, ready_url, timeout)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log:
            log.close()
