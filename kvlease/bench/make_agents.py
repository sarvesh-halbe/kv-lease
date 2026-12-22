"""Write closed-loop workloads for an N-agent sweep, all from one workload seed.

Every file holds the same --total-jobs jobs (same seed, same sizes) in the
same order. The N agents share that one queue, each taking the next job when
its last one finishes, so every N does exactly the same total work and only
the concurrency changes.

run.py --agents N calls make_workload directly and saves the result next to
the results file; this script is for writing workload files by hand.

Job sizes copy a reference trace (default configs/smoke.json): turns per job,
first-turn input, tool output and output tokens use the trace's min..max, and
tool pauses are drawn exponentially with the mean of the trace's nonzero
pauses. Each file records these settings under "generator", so it can be
remade exactly.

A pause seed redraws only the tool-pause lengths (same distribution and mean)
from its own random stream, keeping every job, turn count, token size and
prompt. Without one, the pauses come from the workload seed's stream, as in
every run before pause seeds existed.

--pause-dist mix (needs a pause seed) draws each pause from a two-part mix
instead: 70% exponential with mean 0.3 s, 30% with mean 4.2 s, so the overall
mean stays 1.47 s but short and long tool calls are separate. The default,
exp, is the single exponential above.

Usage (repo root):
    python -m kvlease.bench.make_agents --seed 1 --total-jobs 48 --agents 4 8 12 16
    # writes configs/agents-4.json, agents-8.json, agents-12.json, agents-16.json
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from kvlease.bench.workload import Job, Workload, load_jobs, save_workload, synthetic_jobs


def sizes_from_trace(jobs: list[Job]) -> dict:
    """synthetic_jobs size settings that match a trace's ranges."""
    def span(xs):
        return [min(xs), max(xs)]
    pauses = [t.tool_seconds for j in jobs for t in j.turns if t.tool_seconds > 0]
    return {
        "turns_per_job": span([len(j.turns) for j in jobs]),
        "first_input_tokens": span([j.turns[0].new_input_tokens for j in jobs]),
        "tool_output_tokens": span([t.new_input_tokens for j in jobs for t in j.turns[1:]]),
        "output_tokens": span([t.output_tokens for j in jobs for t in j.turns]),
        "tool_seconds_mean": round(sum(pauses) / len(pauses), 3),
    }


# --pause-dist mix: (share, mean seconds) of each exponential part. Mean 0.7*0.3 + 0.3*4.2 = 1.47 s.
PAUSE_MIX = ((0.7, 0.3), (0.3, 4.2))
PAUSE_DISTS = ("exp", "mix")


def redraw_pauses(jobs: list[Job], pause_seed: int, mean_s: float, dist: str = "exp") -> None:
    """Give every non-last turn a new pause from the pause seed; last turns stay 0.
    exp: exponential with mean mean_s. mix: pick a PAUSE_MIX part by its share,
    then draw from that part's exponential (mean_s is not used)."""
    if dist not in PAUSE_DISTS:
        raise ValueError(f"unknown pause distribution {dist!r}")
    rng = random.Random(f"pause-{pause_seed}")
    for j in jobs:
        for t in j.turns[:-1]:
            if dist == "exp":
                t.tool_seconds = rng.expovariate(1.0 / mean_s)
            else:
                u, mean = rng.random(), PAUSE_MIX[-1][1]
                for share, m in PAUSE_MIX:
                    if u < share:
                        mean = m
                        break
                    u -= share
                t.tool_seconds = rng.expovariate(1.0 / mean)


def make_workload(
    total_jobs: int, n_agents: int, seed: int, sizes: dict, like: str, pause_seed: int | None = None,
    pause_dist: str = "exp",
) -> Workload:
    if n_agents < 1:
        raise ValueError("need at least one agent")
    if pause_dist != "exp" and pause_seed is None:
        raise ValueError("--pause-dist other than exp needs --pause-seed")
    # jobs_per_second only sets arrival_s, which closed loop ignores; zero it to avoid confusion.
    jobs = synthetic_jobs(total_jobs, jobs_per_second=1.0, seed=seed,
                          **{k: tuple(v) if isinstance(v, list) else v for k, v in sizes.items()})
    for j in jobs:
        j.arrival_s = 0.0
    generator = {"script": "python -m kvlease.bench.make_agents", "seed": seed,
                 "total_jobs": total_jobs, "like": like, **sizes}
    if pause_seed is not None:
        redraw_pauses(jobs, pause_seed, sizes["tool_seconds_mean"], pause_dist)
        generator["pause_seed"] = pause_seed
        if pause_dist != "exp":  # exp records nothing new, so older files still match
            generator["pause_dist"] = pause_dist
            generator["pause_mix"] = [{"share": sh, "mean_s": m} for sh, m in PAUSE_MIX]
    meta = {
        "generator": generator,
        "arrival": {"mode": "closed_loop", "agents": n_agents, "queue": "shared, in job order",
                    "start": "all agents start at t=0"},
    }
    return Workload(jobs=jobs, agents=n_agents, meta=meta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="workload seed (job shapes), shared by all files")
    p.add_argument("--total-jobs", type=int, default=48)
    p.add_argument("--agents", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--like", default="configs/smoke.json", help="trace whose size ranges to copy")
    p.add_argument("--pause-seed", type=int, help="redraw only the tool pauses from this seed")
    p.add_argument("--pause-dist", choices=PAUSE_DISTS, default="exp",
                   help="with --pause-seed: exp (default) or mix (70%% mean 0.3 s, 30%% mean 4.2 s)")
    p.add_argument("--out-dir", default="configs")
    a = p.parse_args()
    sizes = sizes_from_trace(load_jobs(a.like))
    for n in a.agents:
        w = make_workload(a.total_jobs, n, a.seed, sizes, a.like, a.pause_seed, a.pause_dist)
        path = Path(a.out_dir) / f"agents-{n}.json"
        save_workload(w, path)
        print(f"wrote {path}: {n} agents sharing a queue of {a.total_jobs} jobs")


if __name__ == "__main__":
    main()
