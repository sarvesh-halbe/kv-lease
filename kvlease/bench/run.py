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

Which workload runs:
  --agents N    generate a closed-loop workload now: --total-jobs jobs from
                --workload-seed, sized like --like, shared by N agents. The
                same workload seed gives the same jobs for every N. The exact
                workload and its settings are saved next to the results, as
                <out>.workload.json, so the run can be replayed with --workload.
  --workload F  replay a saved workload file (open or closed loop).
  neither       the run config's workload file.

Several servers: --servers URL1,URL2 --route round-robin|sticky picks a server
for each turn (routing.py). Every server must have been started from the same
config by serve_pair.py, which only changes the port; each one is checked and
reset. The run is recorded as <config name>-<route>, with each server's
settings under "servers".

Usage (repo root, venv active, server started with serve.py):
    python -m kvlease.bench.run configs/runs/smoke-0.5b.json --out results/smoke-vllm-4.jsonl
    python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents 8 \
        --out results/llama8b-agents-8.jsonl
    python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json \
        --workload results/llama8b-agents-8.workload.json --out results/llama8b-agents-8-again.jsonl
    python -m kvlease.bench.run configs/runs/llama3b-awq-1024-x2.json --agents 16 \
        --servers http://localhost:8001,http://localhost:8002 --route sticky --out results/sticky-a16.jsonl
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
from urllib.parse import urlsplit

import aiohttp

from kvlease.bench.make_agents import PAUSE_DISTS, make_workload, sizes_from_trace
from kvlease.bench.metrics import first_turn_hit_rate, summarize
from kvlease.bench.replay import print_server_metrics, replay
from kvlease.bench.routing import ROUTES, Router, parse_servers
from kvlease.bench.serve import RESULTS, load_run_config, read_state, server_settings
from kvlease.bench.workload import Workload, load_jobs, load_workload, save_workload

FIRST_TURN_WARN = 0.05


async def reset_prefix_cache(url: str, attempts: int = 10, wait_s: float = 1.0,
                             cpu_too: bool = False) -> None:
    """Reset the server's prefix cache, or raise. vLLM refuses while blocks are held, so retry.
    cpu_too also empties the CPU copy a server with kv_offloading_size keeps."""
    query = "?reset_external=true" if cpu_too else ""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        for _ in range(attempts):
            async with session.post(f"{url}/reset_prefix_cache{query}") as resp:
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


def workload_path_for(out: str | Path) -> Path:
    """Where a generated workload is saved: results/x.jsonl -> results/x.workload.json."""
    return Path(out).with_suffix(".workload.json")


def pick_workload(
    cfg: dict, out: str | Path, agents: int | None = None, workload: str | None = None,
    workload_seed: int = 1, total_jobs: int = 48, like: str = "configs/smoke.json",
    pause_seed: int | None = None, pause_dist: str = "exp",
) -> tuple[Workload, str, bool]:
    """Return (workload, its path, whether it was generated for this run)."""
    if agents is not None and workload is not None:
        raise ValueError("give --agents or --workload, not both")
    if pause_seed is not None and agents is None:
        raise ValueError("--pause-seed works only with --agents")
    if agents is not None:
        w = make_workload(total_jobs, agents, workload_seed, sizes_from_trace(load_jobs(like)), like,
                          pause_seed, pause_dist)
        path = workload_path_for(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_workload(w, path)  # saved before the run, so it survives a crash
        return w, str(path), True
    path = workload if workload is not None else cfg["workload"]
    return load_workload(path), path, False


def check_server(cfg: dict) -> dict:
    state = read_state(cfg["port"])
    if state is None:
        sys.exit(f"no server state for port {cfg['port']}; start it with "
                 f"python -m kvlease.bench.serve <config>")
    if state["server"] != server_settings(cfg):
        sys.exit(f"server on port {cfg['port']} was started with {state['server']}, "
                 f"config wants {server_settings(cfg)}; restart it with serve.py")
    return state


def check_servers(cfg: dict, urls: list[str]) -> list[dict]:
    """The state of each local server, after checking it matches the config on its own port."""
    states = []
    for u in urls:
        parts = urlsplit(u)
        if parts.hostname not in ("localhost", "127.0.0.1") or parts.port is None:
            sys.exit(f"{u}: --servers needs http://localhost:PORT, so the server can be checked")
        states.append(check_server({**cfg, "port": parts.port}))
    return states


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--agents", type=int, help="generate a closed-loop workload for N agents")
    src.add_argument("--workload", help="replay a saved workload file instead of the config's")
    p.add_argument("--workload-seed", type=int, default=1, help="with --agents: seed for the job shapes")
    p.add_argument("--total-jobs", type=int, default=48, help="with --agents: jobs in the shared queue")
    p.add_argument("--like", default="configs/smoke.json", help="with --agents: trace whose sizes to copy")
    p.add_argument("--pause-seed", type=int,
                   help="with --agents: redraw only the tool pauses from this seed; "
                        "default: pauses from the workload seed, as before")
    p.add_argument("--pause-dist", choices=PAUSE_DISTS, default="exp",
                   help="with --pause-seed: exp (default, one exponential) or mix "
                        "(70%% mean 0.3 s, 30%% mean 4.2 s)")
    p.add_argument("--servers", help="URL1,URL2,...: several servers started from this config")
    p.add_argument("--route", choices=ROUTES, help="with --servers: how to pick each turn's server")
    p.add_argument("--seed", type=int, help="filler-text seed; default: a fresh random seed")
    p.add_argument("--sample-interval", type=float, default=1.0)
    a = p.parse_args()

    if a.route and not a.servers:
        p.error("--route needs --servers")
    cfg = load_run_config(a.config)
    if a.servers:
        urls = parse_servers(a.servers)
        try:
            Router(urls, a.route)
        except ValueError as e:
            p.error(str(e))
        states = check_servers(cfg, urls)
    else:
        urls = [f"http://localhost:{cfg['port']}"]
        states = [check_server(cfg)]
    state = states[0]
    try:
        w, workload, generated = pick_workload(cfg, a.out, a.agents, a.workload,
                                               a.workload_seed, a.total_jobs, a.like, a.pause_seed,
                                               a.pause_dist)
    except ValueError as e:
        sys.exit(str(e))
    if generated:
        pauses = "" if a.pause_seed is None else f", pause seed {a.pause_seed}"
        if a.pause_dist != "exp":
            pauses += f", {a.pause_dist} pauses"
        print(f"generated {w.agents}-agent workload ({len(w.jobs)} jobs, workload seed "
              f"{a.workload_seed}{pauses}) -> {workload}")

    seed = a.seed if a.seed is not None else secrets.randbelow(2**31)
    if seed in used_seeds(workload):
        print(f"WARNING: seed {seed} was already used with {workload}; "
              f"prompts will repeat an earlier run", file=sys.stderr)

    for url in urls:
        asyncio.run(reset_prefix_cache(url, cpu_too=bool(cfg.get("kv_offloading_size"))))
    print(f"prefix cache reset; seed {seed}")

    started = datetime.now().isoformat(timespec="seconds")
    recs, server = asyncio.run(replay(w.jobs, urls, cfg["model"], a.out, seed=seed,
                                      sample_interval_s=a.sample_interval, agents=w.agents, route=a.route))
    first = first_turn_hit_rate([asdict(r) for r in recs])
    run = {
        "record": "run", "name": cfg["name"], "config": a.config, "workload": workload,
        "workload_generated": generated,
        "arrival": w.meta.get("arrival"), "workload_generator": w.meta.get("generator"),
        "seed": seed, "started": started, "prefix_cache_reset": True,
        "server": state["server"], "server_cmd": state["cmd"], "server_env": state["env"],
        "kv_cache": state["kv_cache"], "first_turn_prefix_hit_rate": first,
    }
    if len(urls) > 1:
        # The fields above describe the first server; the others differ only in port.
        run.update(name=f"{cfg['name']}-{a.route}", route=a.route, servers=[
            {"url": u, "server": s["server"], "server_cmd": s["cmd"], "kv_cache": s["kv_cache"]}
            for u, s in zip(urls, states)])
    with open(a.out, "a") as f:
        f.write(json.dumps(run) + "\n")

    errors = sum(r.error is not None for r in recs)
    blocks = ", ".join(f"{s['kv_cache']['kv_blocks']} (vLLM reports {s['kv_cache']['num_gpu_blocks_reported']})"
                       for s in states)
    print(f"wrote {len(recs)} turn records to {a.out} ({errors} errors); "
          f"gpu_memory_utilization {cfg['gpu_memory_utilization']}, KV blocks {blocks}")
    print_server_metrics(server)
    s = summarize(a.out)
    ag, rq = s["in_flight_agents"], s["in_flight_requests"]
    t = s["ttft_s"]
    print(f"TTFT mean {t['mean'] * 1000:.0f} ms, p95 {t['p95'] * 1000:.0f} ms, "
          f"longest {t['max'] * 1000:.0f} ms (client side, includes queue wait)")
    if ag:
        full = (f", all {ag['n']} in flight {ag['all_in_flight_fraction']:.0%} of the run"
                if "n" in ag else "")
        print(f"in flight: agents peak {ag['peak']} mean {ag['mean']:.2f}{full}; "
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
