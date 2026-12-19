"""Write closed-loop workloads for an N-agent sweep, all from one workload seed.

Every file holds the same --total-jobs jobs (same seed, same sizes), split
evenly over N agents, so every N does exactly the same total work and only
the concurrency changes. Agent a runs jobs a, a+N, a+2N, ... in that order.

Job sizes copy a reference trace (default configs/smoke.json): turns per job,
first-turn input, tool output and output tokens use the trace's min..max, and
tool pauses are drawn exponentially with the mean of the trace's nonzero
pauses. Each file records these settings under "generator", so it can be
remade exactly.

Usage (repo root):
    python -m kvlease.bench.make_agents --seed 1 --total-jobs 48 --agents 4 8 12 16
    # writes configs/agents-4.json, agents-8.json, agents-12.json, agents-16.json
"""

from __future__ import annotations

import argparse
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


def make_workload(total_jobs: int, n_agents: int, seed: int, sizes: dict, like: str) -> Workload:
    if total_jobs % n_agents:
        raise ValueError(f"{total_jobs} jobs do not split evenly over {n_agents} agents")
    # jobs_per_second only sets arrival_s, which closed loop ignores; zero it to avoid confusion.
    jobs = synthetic_jobs(total_jobs, jobs_per_second=1.0, seed=seed,
                          **{k: tuple(v) if isinstance(v, list) else v for k, v in sizes.items()})
    for j in jobs:
        j.arrival_s = 0.0
    per_agent = total_jobs // n_agents
    agents = [[jobs[a + i * n_agents].job_id for i in range(per_agent)] for a in range(n_agents)]
    meta = {
        "generator": {"script": "python -m kvlease.bench.make_agents", "seed": seed,
                      "total_jobs": total_jobs, "like": like, **sizes},
        "arrival": {"mode": "closed_loop", "agents": n_agents, "jobs_per_agent": per_agent,
                    "start": "all agents start at t=0"},
    }
    return Workload(jobs=jobs, agents=agents, meta=meta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="workload seed (job shapes), shared by all files")
    p.add_argument("--total-jobs", type=int, default=48)
    p.add_argument("--agents", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--like", default="configs/smoke.json", help="trace whose size ranges to copy")
    p.add_argument("--out-dir", default="configs")
    a = p.parse_args()
    sizes = sizes_from_trace(load_jobs(a.like))
    for n in a.agents:
        w = make_workload(a.total_jobs, n, a.seed, sizes, a.like)
        path = Path(a.out_dir) / f"agents-{n}.json"
        save_workload(w, path)
        print(f"wrote {path}: {n} agents x {a.total_jobs // n} jobs")


if __name__ == "__main__":
    main()
