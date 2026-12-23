"""Launch vLLM from a run config, and record what it actually set up.

A run config is a small JSON file naming the server settings and the workload:

    {
      "name": "smoke-0.5b",
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "port": 8000,
      "gpu_memory_utilization": 0.5,
      "num_gpu_blocks": null,          # optional; null lets vLLM size the KV cache
      "max_model_len": null,           # optional; null uses the model's full context
      "workload": "configs/smoke.json"
    }

Optional key for stock vLLM and the fork:

      "kv_offloading_size": 20         # --kv-offloading-size GiB: keep a copy of KV
                                       # blocks in CPU RAM (left out = off)

Optional keys for our vLLM fork (sarvesh-halbe/vllm-kvlease), left out for stock:

      "venv": "~/kvlease-ttl-env",     # run that venv's vllm, with its CUDA_HOME
      "kv_pin_ttl": 2.0,               # --kv-pin-ttl seconds (0 = off)
      "kv_reorder": false,             # --kv-reorder: pinned jobs first, then job-level FCFS
      "kv_reorder_max_wait": 0.0,      # --kv-reorder-max-wait seconds (0 = off)
      "kv_pin_benefit": "auto",        # --kv-pin-benefit auto|recompute|reload
                                       #   (fork branch ttl-offload-aware)
      "kv_pin_queue_term": false,      # --kv-pin-queue-term: add the queue wait a pin
                                       #   spares to its gain (fork branch ttl-queue-term)
      "kv_pin_queue_cap": 0.0          # --kv-pin-queue-cap seconds (0 = no cap)

The server is started in dev mode (VLLM_SERVER_DEV_MODE=1) so that
POST /reset_prefix_cache exists, and in the background with its log in
results/. Once it is healthy, we read the KV cache size from the startup log
("GPU KV cache size: N tokens") and divide by the block size to get the block
count. A state file, results/server-<port>.json, records the settings, the
command, the log path and the KV numbers, so run.py can check that the
server it talks to matches the config.

Run from the repo root with the venv active (it supplies vllm and CUDA_HOME):

    python -m kvlease.bench.serve configs/runs/smoke-0.5b.json          # start
    python -m kvlease.bench.serve configs/runs/smoke-0.5b.json --stop   # stop
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

RESULTS = Path("results")
REQUIRED = ("name", "model", "port", "gpu_memory_utilization", "workload")
# The keys that define the server. A running server must match these exactly.
SERVER_KEYS = ("model", "port", "gpu_memory_utilization", "num_gpu_blocks", "max_model_len")
# Optional keys (all but the first are fork-only): part of the server settings only
# when set, so stock configs and the state files of stock servers stay as they were.
FORK_KEYS = ("kv_offloading_size", "venv", "kv_pin_ttl", "kv_pin_policy", "kv_pin_ttl_max",
             "kv_pin_benefit", "kv_pin_queue_term", "kv_pin_queue_cap", "kv_reorder",
             "kv_reorder_max_wait")


def load_run_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    cfg.setdefault("num_gpu_blocks", None)
    cfg.setdefault("max_model_len", None)
    return cfg


def server_settings(cfg: dict) -> dict:
    out = {k: cfg[k] for k in SERVER_KEYS}
    out.update({k: cfg[k] for k in FORK_KEYS if cfg.get(k) is not None})
    return out


def venv_dir(cfg: dict) -> Path | None:
    return Path(cfg["venv"]).expanduser() if cfg.get("venv") else None


def server_env(cfg: dict) -> dict[str, str]:
    """Environment the server needs beyond ours: dev mode, plus the fork's venv."""
    env = {"VLLM_SERVER_DEV_MODE": "1"}
    venv = venv_dir(cfg)
    if venv is not None:
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = f"{venv / 'bin'}:{os.environ.get('PATH', '')}"
        if (venv / "cuda13").is_dir():
            env["CUDA_HOME"] = str(venv / "cuda13")
    return env


def build_command(cfg: dict) -> list[str]:
    # Use the config's venv if it names one, else the vllm next to this Python,
    # so the venv's copy runs even without PATH set.
    venv = venv_dir(cfg)
    if venv is not None:
        exe = venv / "bin" / "vllm"
        if not exe.exists():  # never fall back to another vllm on PATH
            raise FileNotFoundError(f"{exe} not found (venv in the run config)")
        first = str(exe)
    else:
        exe = Path(sys.executable).parent / "vllm"
        first = str(exe) if exe.exists() else "vllm"
    cmd = [first, "serve", cfg["model"],
           "--port", str(cfg["port"]),
           "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
           # Puts cached_tokens in each response's usage, so we can see hits per turn.
           "--enable-prompt-tokens-details"]
    if cfg.get("max_model_len") is not None:
        cmd += ["--max-model-len", str(cfg["max_model_len"])]
    if cfg.get("num_gpu_blocks") is not None:
        cmd += ["--num-gpu-blocks-override", str(cfg["num_gpu_blocks"])]
    if cfg.get("kv_offloading_size") is not None:
        cmd += ["--kv-offloading-size", str(cfg["kv_offloading_size"])]
    if cfg.get("kv_pin_ttl") is not None:
        cmd += ["--kv-pin-ttl", str(cfg["kv_pin_ttl"])]
    if cfg.get("kv_pin_policy") is not None:
        cmd += ["--kv-pin-policy", cfg["kv_pin_policy"]]
    if cfg.get("kv_pin_ttl_max") is not None:
        cmd += ["--kv-pin-ttl-max", str(cfg["kv_pin_ttl_max"])]
    if cfg.get("kv_pin_benefit") is not None:
        cmd += ["--kv-pin-benefit", cfg["kv_pin_benefit"]]
    if cfg.get("kv_pin_queue_term"):
        cmd += ["--kv-pin-queue-term"]
    if cfg.get("kv_pin_queue_cap") is not None:
        cmd += ["--kv-pin-queue-cap", str(cfg["kv_pin_queue_cap"])]
    if cfg.get("kv_reorder"):
        cmd += ["--kv-reorder"]
    if cfg.get("kv_reorder_max_wait") is not None:
        cmd += ["--kv-reorder-max-wait", str(cfg["kv_reorder_max_wait"])]
    return cmd


def parse_kv_cache_tokens(log_text: str) -> int | None:
    """KV cache size in tokens from the startup log (the last one, if restarted)."""
    found = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log_text)
    return int(found[-1].replace(",", "")) if found else None


def parse_cache_config(metrics_text: str) -> dict[str, str]:
    """Labels of vllm:cache_config_info, e.g. block_size and num_gpu_blocks."""
    for line in metrics_text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            return dict(re.findall(r'(\w+)="([^"]*)"', line.split("}", 1)[0]))
    return {}


def state_path(port: int) -> Path:
    return RESULTS / f"server-{port}.json"


def read_state(port: int) -> dict | None:
    p = state_path(port)
    return json.loads(p.read_text()) if p.exists() else None


def _get(url: str, timeout: float = 5) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, ""
    except (urllib.error.URLError, OSError):
        return 0, ""


def kv_cache_info(log_path: Path, url: str) -> dict:
    tokens = parse_kv_cache_tokens(log_path.read_text(errors="replace"))
    cc = parse_cache_config(_get(f"{url}/metrics")[1])
    block_size = int(cc["block_size"]) if cc.get("block_size", "").isdigit() else None
    return {
        "kv_cache_tokens": tokens,
        "block_size": block_size,
        "kv_blocks": tokens // block_size if tokens and block_size else None,
        # vLLM's own count, as a cross-check of the log-derived one.
        "num_gpu_blocks_reported": int(cc["num_gpu_blocks"]) if cc.get("num_gpu_blocks", "").isdigit() else None,
    }


def launch(cfg: dict, timeout_s: float = 900) -> dict:
    url = f"http://localhost:{cfg['port']}"
    if _get(f"{url}/health")[0]:
        raise RuntimeError(f"something is already serving on port {cfg['port']}; stop it first")
    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = RESULTS / f"server-{cfg['port']}-{stamp}.log"
    cmd = build_command(cfg)
    extra_env = server_env(cfg)
    env = {**os.environ, **extra_env}
    with log_path.open("w") as log:
        # Own session, so the server outlives this script and --stop can kill its whole group.
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    print(f"started pid {proc.pid}, log {log_path}")
    print("  " + " ".join(cmd))

    deadline = time.monotonic() + timeout_s
    while _get(f"{url}/health")[0] != 200:
        if proc.poll() is not None:
            tail = "".join(log_path.read_text(errors="replace").splitlines(True)[-20:])
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; last log lines:\n{tail}")
        if time.monotonic() > deadline:
            os.killpg(proc.pid, signal.SIGTERM)  # no state file yet, so --stop could not find it
            raise RuntimeError(f"vLLM not healthy after {timeout_s:.0f} s; see {log_path}")
        time.sleep(2)

    state = {
        "pid": proc.pid, "cmd": cmd, "env": extra_env,
        "server": server_settings(cfg), "log": str(log_path),
        "started": datetime.now().isoformat(timespec="seconds"),
        "kv_cache": kv_cache_info(log_path, url),
    }
    state_path(cfg["port"]).write_text(json.dumps(state, indent=2) + "\n")
    return state


def stop(port: int, timeout_s: float = 60) -> None:
    state = read_state(port)
    if state is None:
        raise RuntimeError(f"no {state_path(port)}; this script did not start the server on {port}")
    pid = state["pid"]
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except FileNotFoundError:
        cmdline = ""
    if "vllm" in cmdline:  # don't kill an unrelated process that reused the pid
        os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout_s
        while Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
            time.sleep(1)
        if Path(f"/proc/{pid}").exists():
            os.killpg(pid, signal.SIGKILL)
    state_path(port).unlink()
    print(f"stopped pid {pid}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    cfg = load_run_config(a.config)
    if a.stop:
        stop(cfg["port"])
        return
    state = launch(cfg)
    print(json.dumps({"server": state["server"], "kv_cache": state["kv_cache"]}, indent=2))


if __name__ == "__main__":
    main()
