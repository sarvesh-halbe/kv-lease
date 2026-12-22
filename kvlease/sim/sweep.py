"""Run the router simulation grid and print the tables in docs/router-sim.md.

Rule, fixed before the first sweep: in a cell, ours beats ours-no-ttl if the
paired difference in mean job completion time (JCT) has a 95% confidence
interval that excludes 0 and is at least 2% in size.

Usage (repo root, about 3 minutes on 10 cores; --settings runs a part):
    python -m kvlease.sim.sweep --out results/router-sim.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from kvlease.bench.make_agents import make_workload, sizes_from_trace
from kvlease.bench.workload import load_jobs
from kvlease.sim.router_sim import POLICIES, Config, simulate

REPS = 10                   # enough: a 20-rep trial had half-widths under 0.8%
SEED0 = 100                 # workload and pause seeds 100.., so 1-6 stay reserved
JOBS_PER_INSTANCE = 48
SMALL = 0.4                 # 3B step and prefill time as a share of the 8B's (assumed)
T_RATIO = 2.0 / 1.47        # keep the TTL at the same multiple of the mean pause
INSTANCES, PAUSES, LOADS = (2, 4, 8), (1.47, 5.0, 10.0), (8, 12, 24)
CPU_BLOCKS = 5851           # 10 GiB per instance at 1.75 MiB per block
# name: (blocks, speed scale, fixed TTL or None to scale it with the pause[, cap_wait])
SETTINGS = {
    "main": (1024, SMALL, None),
    "1,500 blocks": (1500, SMALL, None),
    "T = 2 s": (1024, SMALL, 2.0),
    "8B speed": (1024, 1.0, None),
    # Added after the first results: the wait cap could have hidden a TTL effect.
    "no wait cap": (1024, SMALL, None, False),
    "no wait cap, T = 2 s": (1024, SMALL, 2.0, False),
}
# These checks only test ours against ours-no-ttl.
VERDICT_ONLY = ("T = 2 s", "8B speed", "no wait cap", "no wait cap, T = 2 s")
MIN_GAIN = 0.02
T95 = 2.262                 # Student t, 9 degrees of freedom


def run_one(args: tuple) -> dict:
    setting, n, pause, load, offload, rep, policy = args
    blocks, speed, ttl, *cap = SETTINGS[setting]
    base = Config()
    c = Config(instances=n, blocks=blocks, cpu_blocks=CPU_BLOCKS if offload else 0,
               ttl=T_RATIO * pause if ttl is None else ttl, step_s=base.step_s * speed,
               seq_s=base.seq_s * speed, prefill_s=base.prefill_s * speed,
               cap_wait=cap[0] if cap else True)
    sizes = {**sizes_from_trace(load_jobs("configs/smoke.json")), "tool_seconds_mean": pause}
    w = make_workload(JOBS_PER_INSTANCE * n, load * n, SEED0 + rep, sizes, "configs/smoke.json", SEED0 + rep)
    r = simulate(w.jobs, w.agents, policy, c)
    return dict(setting=setting, n=n, pause=pause, load=load, offload=offload, rep=rep, policy=policy,
                jct=st.mean(r.jct), p95=sorted(r.jct)[int(0.95 * len(r.jct))],
                thr=len(r.jct) / r.span, prefill=r.prefill / r.turns, moves=r.moves / r.turns,
                differ=r.differ / r.turns, short=r.short / r.turns, hit_gpu=r.hit_gpu / r.prompt,
                hit_cpu=r.hit_cpu / r.prompt)


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    """Mean of a - b relative to b's mean, and its 95% half-width."""
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(b)
    return st.mean(d) / m, T95 * st.stdev(d) / len(d) ** 0.5 / m


def verdict(d: float, h: float) -> str:
    if abs(d) <= h:
        return "no difference"
    if abs(d) < MIN_GAIN:
        return "better, under 2%" if d < 0 else "worse, under 2%"
    return "BETTER" if d < 0 else "WORSE"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/router-sim.json")
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    a = p.parse_args()
    cells = list(product(a.settings, INSTANCES, PAUSES, LOADS, (False, True)))
    todo = [(*c, rep, pol) for c in cells for rep in range(REPS)
            for pol in (POLICIES[2:] if c[0] in VERDICT_ONLY else POLICIES)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        rows = list(ex.map(run_one, todo, chunksize=16))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows))
    print_tables(rows)


def print_tables(rows: list[dict]) -> None:
    by: dict = {}
    for r in rows:
        by.setdefault(r["setting"], {}).setdefault((r["offload"], r["n"], r["pause"], r["load"]), {}).setdefault(
            r["policy"], []).append(r)
    for s, cells in by.items():
        print(f"\n### {s}\n")
        print("| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) "
              "| Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |")
        print("|" + "---|" * 10)
        for (off, n, pause, load), g in sorted(cells.items()):
            def show(k, fmt):
                return " / ".join(format(st.mean(r[k] for r in g[p]), fmt) for p in POLICIES if p in g)
            d, h = paired(*([r["jct"] for r in g[p]] for p in ("ours", "ours-no-ttl")))
            print(f"| {'yes' if off else 'no'} | {n} | {pause:g} | {load} | {show('jct', '.1f')} | {show('thr', '.2f')} "
                  f"| {show('prefill', '.0f')} | {show('moves', '.0%')} | {d:+.1%} ± {h:.1%} | {verdict(d, h)} |")


if __name__ == "__main__":
    main()
