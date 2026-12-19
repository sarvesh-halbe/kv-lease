"""Run one experiment from a run config, from a clean prefix cache.

Before replaying, this:
  1. checks the server on the config's port was started by serve.py with the
     same settings (model, gpu_memory_utilization, num_gpu_blocks),
  2. resets its prefix cache (POST /reset_prefix_cache; needs dev mode,
     which serve.py turns on), retrying while blocks are still held,
  3. picks a fresh random seed unless --seed is given, and warns if that
     seed was already used with this workload in results/.
Afterwards it warns if more than FIRST_TURN_WARN of first-turn prompt tokens
hit the prefix cache: those prompts are new, so a high rate means the cache
was not really clean (or prompts repeat across jobs).

The seed changes the filler text, so two runs never send the same prompts.
Together with the reset, a run's cache hits can only come from its own traffic.

The results file gets one extra line, {"record": "run", ...}, with the config,
seed, server command and settings, and the KV block count.

--workload replaces the config's workload file, so one server config can run
several workloads (e.g. the N-agent sweep). Open- and closed-loop files both work.

Usage (repo root, venv active, server started with serve.py):
    python -m kvlease.bench.run configs/runs/smoke-0.5b.json --out results/smoke-vllm-4.jsonl
    python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json \
        --workload configs/agents-8.json --out results/llama8b-agents-8.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import aiohttp

from kvlease.bench.metrics import first_turn_hit_rate, summarize
from kvlease.bench.replay import print_server_metrics, replay
from kvlease.bench.serve import RESULTS, load_run_config, read_state, server_settings
from kvlease.bench.workload import load_workload

FIRST_TURN_WARN = 0.05


async def reset_prefix_cache(url: str, attempts: int = 10, wait_s: float = 1.0) -> None:
    """Reset the server's prefix cache, or raise. vLLM refuses while blocks are held, so retry."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        for _ in range(attempts):
            async with session.post(f"{url}/reset_prefix_cache") as resp:
                if resp.status == 404:
                    raise RuntimeError("POST /reset_prefix_cache is 404: server is not in dev mode "
                                       "(start it with serve.py, which sets VLLM_SERVER_DEV_MODE=1)")
                resp.raise_for_status()
                if (await resp.json()).get("success"):
                    return
            await asyncio.sleep(wait_s)
    raise RuntimeError(f"prefix cache reset still failing after {attempts} tries")


def used_seeds(workload: str, results_dir: Path = RESULTS) -> set[int]:
    """Seeds already recorded with this workload in earlier results files."""
    seeds = set()
    for f in results_dir.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if '"record": "run"' in line:
                r = json.loads(line)
                if r.get("workload") == workload:
                    seeds.add(r["seed"])
    return seeds


def pick_workload(cfg: dict, override: str | None) -> str:
    return override if override is not None else cfg["workload"]


def check_server(cfg: dict) -> dict:
    state = read_state(cfg["port"])
    if state is None:
        sys.exit(f"no server state for port {cfg['port']}; start it with "
                 f"python -m kvlease.bench.serve <config>")
    if state["server"] != server_settings(cfg):
        sys.exit(f"server on port {cfg['port']} was started with {state['server']}, "
                 f"config wants {server_settings(cfg)}; restart it with serve.py")
    return state


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--workload", help="workload file to run instead of the config's")
    p.add_argument("--seed", type=int, help="default: a fresh random seed")
    p.add_argument("--sample-interval", type=float, default=1.0)
    a = p.parse_args()

    cfg = load_run_config(a.config)
    state = check_server(cfg)
    url = f"http://localhost:{cfg['port']}"
    workload = pick_workload(cfg, a.workload)
    w = load_workload(workload)

    seed = a.seed if a.seed is not None else secrets.randbelow(2**31)
    if seed in used_seeds(workload):
        print(f"WARNING: seed {seed} was already used with {workload}; "
              f"prompts will repeat an earlier run", file=sys.stderr)

    asyncio.run(reset_prefix_cache(url))
    print(f"prefix cache reset; seed {seed}")

    started = datetime.now().isoformat(timespec="seconds")
    recs, server = asyncio.run(replay(w.jobs, url, cfg["model"], a.out, seed=seed,
                                      sample_interval_s=a.sample_interval, agents=w.agents))
    first = first_turn_hit_rate([asdict(r) for r in recs])
    run = {
        "record": "run", "name": cfg["name"], "config": a.config, "workload": workload,
        "arrival": w.meta.get("arrival"), "workload_generator": w.meta.get("generator"),
        "seed": seed, "started": started, "prefix_cache_reset": True,
        "server": state["server"], "server_cmd": state["cmd"], "server_env": state["env"],
        "kv_cache": state["kv_cache"], "first_turn_prefix_hit_rate": first,
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(run) + "\n")

    errors = sum(r.error is not None for r in recs)
    kv = state["kv_cache"]
    print(f"wrote {len(recs)} turn records to {a.out} ({errors} errors); "
          f"gpu_memory_utilization {cfg['gpu_memory_utilization']}, "
          f"KV blocks {kv['kv_blocks']} (vLLM reports {kv['num_gpu_blocks_reported']})")
    print_server_metrics(server)
    s = summarize(a.out)
    ag, rq = s["in_flight_agents"], s["in_flight_requests"]
    if ag:
        print(f"in flight: agents peak {ag['peak']} mean {ag['mean']:.2f}, "
              f"requests peak {rq['peak']} mean {rq['mean']:.2f}")
    if first is None:
        print("WARNING: server reported no cached_tokens; can't check first-turn hits "
              "(was it started with --enable-prompt-tokens-details?)", file=sys.stderr)
    elif first > FIRST_TURN_WARN:
        print(f"WARNING: first-turn prefix hit rate {first:.1%} is above {FIRST_TURN_WARN:.0%}; "
              f"the cache was probably not clean, so this run's hit rate is inflated", file=sys.stderr)
    else:
        print(f"first-turn prefix hit rate {first:.1%} (clean cache)")


if __name__ == "__main__":
    main()
