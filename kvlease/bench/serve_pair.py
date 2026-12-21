"""Start two (or more) vLLM servers from one run config on one GPU, one after the other.

Every server gets the config's settings; only the port differs. The next one
starts only once the last is healthy, because vLLM checks and measures free GPU
memory while it starts. If one fails, the ones started here are stopped again.

Before each start this asks nvidia-smi what is on the GPU, and refuses if
another user's process holds more than 1 GB, or if it cannot tell. Our own
processes holding more than 1 GB only get a warning.

gpu_memory_utilization in llama3b-awq-1024-x2.json is 0.45, 5,527 of the
card's 12,282 MiB per server. Expected need: 2,148 weights + ~1,200 runtime
(estimated from the 8B server) + 1,792 KV (1,024 blocks of 1.75 MiB) = ~5,140.
vLLM refuses to start with less than the 5,527 free; the second server should
find about 7,100. Two at 0.45 leave a tenth of the card for the desktop.

Usage (repo root, venv active):
    python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json          # start
    python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json --stop   # stop
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

from kvlease.bench.serve import launch, load_run_config, read_state, stop

LIMIT_MIB = 1024


def parse_gpu_processes(xml: str) -> list[tuple[int, str, int | None]]:
    """(pid, name, MiB or None if not reported) from `nvidia-smi -q -x`, compute and graphics."""
    out = []
    for p in ET.fromstring(xml).iter("process_info"):
        mem = (p.findtext("used_memory") or "").split()
        out.append((int(p.findtext("pid")), p.findtext("process_name") or "?",
                    int(mem[0]) if mem and mem[0].isdigit() else None))
    return out


def owner(pid: int) -> int | None:
    """User id that runs pid, or None if it cannot be found."""
    r = subprocess.run(["ps", "-o", "uid=", "-p", str(pid)], capture_output=True, text=True)
    return int(r.stdout) if r.stdout.strip() else None


def gpu_blockers(procs: list[tuple[int, str, int | None]], me: int, owner_of=owner,
                 ) -> tuple[list[str], list[tuple[int, str]]]:
    """(reasons to refuse, our own big processes as (pid, text)). Unknown owner or memory counts against starting."""
    refuse, warn = [], []
    for pid, name, mib in procs:
        if mib is not None and mib <= LIMIT_MIB:
            continue
        uid = owner_of(pid)
        what = f"pid {pid} ({name}), {'unknown memory' if mib is None else f'{mib} MiB'}"
        if uid == me:
            warn.append((pid, what))
        else:
            refuse.append(f"{what}, {'unknown user' if uid is None else f'user id {uid}'}")
    return refuse, warn


def check_gpu(ours: set[int] = frozenset()) -> None:
    """Exit if another user is using the GPU. ours: process groups started here, not worth a warning."""
    try:
        xml = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True, text=True, check=True, timeout=30).stdout
        procs = parse_gpu_processes(xml)
    except (OSError, subprocess.SubprocessError, ET.ParseError) as e:
        raise RuntimeError(f"cannot check who is using the GPU, so not starting: {e}") from e
    refuse, warn = gpu_blockers(procs, os.getuid())
    if refuse:
        raise RuntimeError("another user is on the GPU, so not starting: " + "; ".join(refuse))
    for pid, what in warn:
        if _group(pid) not in ours:
            print(f"WARNING: we already have {what} on the GPU; the servers may not fit", file=sys.stderr)


def _group(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def launch_all(cfg: dict, ports: list[int]) -> list[dict]:
    states: list[dict] = []
    try:
        for port in ports:
            check_gpu({s["pid"] for s in states})
            state = launch({**cfg, "port": port})
            states.append(state)
            want, got = cfg["num_gpu_blocks"], state["kv_cache"]["num_gpu_blocks_reported"]
            if want is not None and got != want:
                raise RuntimeError(f"server on port {port} has {got} KV blocks, config wants {want}")
    except BaseException:
        for s in reversed(states):
            stop(s["server"]["port"])
        raise
    return states


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--ports", type=int, nargs="+", help="default: the config's port and the next one")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    cfg = load_run_config(a.config)
    ports = a.ports or [cfg["port"], cfg["port"] + 1]
    if len(set(ports)) != len(ports):
        p.error("--ports must differ")
    if a.stop:
        for port in reversed(ports):
            if read_state(port) is None:
                print(f"nothing started by us on port {port}")
            else:
                stop(port)
        return
    try:
        states = launch_all(cfg, ports)
    except RuntimeError as e:
        sys.exit(str(e))
    for s in states:
        print(json.dumps({"server": s["server"], "kv_cache": s["kv_cache"]}))


if __name__ == "__main__":
    main()
