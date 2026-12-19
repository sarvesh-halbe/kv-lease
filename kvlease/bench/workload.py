"""Agent workload description: jobs made of turns.

An agent *job* (also called a "program") is one task, such as fixing one
SWE-Bench bug. It is a sequence of *turns*. In each turn the agent sends the
whole conversation so far to the model, gets an answer, and then runs a tool
for some time before the next turn.

    turn 1: [system + task]                       -> LLM answer -> tool runs
    turn 2: [system + task + answer1 + tool out1] -> LLM answer -> tool runs
    ...

So the prompt grows every turn, and the part that was already sent before is
exactly what the server's KV cache could reuse if it kept it.

This module only *describes* workloads. It loads them from JSON or makes
synthetic ones. The replayer (replay.py) turns them into HTTP traffic.

Two arrival modes:
  open loop    each job starts at its own arrival_s, whatever else is running.
               A workload file is then a bare JSON list of jobs.
  closed loop  all jobs sit in one shared queue, in file order. N agents each
               take the next job from the queue as soon as their last one
               finishes, so exactly N jobs are in flight until the queue runs
               dry. The file is then an object:
               {"arrival": {"mode": "closed_loop", "agents": N, ...},
                "jobs": [...], plus any other keys, e.g. "generator" settings}.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Turn:
    # New tokens appended to the conversation before this turn's request.
    # For turn 1 this is the system prompt plus task; later it is the tool output.
    new_input_tokens: int
    # Tokens the model should generate in this turn.
    output_tokens: int
    # Seconds the tool runs after this turn's answer. 0 for the final turn.
    tool_seconds: float


@dataclass
class Job:
    job_id: str
    # Seconds after the benchmark starts when this job begins.
    arrival_s: float
    turns: list[Turn] = field(default_factory=list)


@dataclass
class Workload:
    jobs: list[Job]
    # None means open loop. Otherwise the number of closed-loop agents sharing the job queue.
    agents: int | None = None
    # Everything else in the file (arrival settings, generator settings), kept as-is.
    meta: dict = field(default_factory=dict)


def load_workload(path: str | Path) -> Workload:
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        return Workload(jobs=_parse_jobs(raw), meta={"arrival": {"mode": "open_loop"}})
    jobs = _parse_jobs(raw["jobs"])
    meta = {k: v for k, v in raw.items() if k not in ("jobs", "agents")}
    mode = raw.get("arrival", {}).get("mode", "open_loop")
    if mode == "open_loop":
        return Workload(jobs=jobs, meta=meta)
    if mode != "closed_loop":
        raise ValueError(f"{path}: unknown arrival mode {mode!r}")
    agents = raw["arrival"].get("agents")
    if not isinstance(agents, int) or agents < 1:
        raise ValueError(f"{path}: closed loop needs arrival.agents >= 1, got {agents!r}")
    ids = [j.job_id for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: job ids must be unique")
    return Workload(jobs=jobs, agents=agents, meta=meta)


def save_workload(w: Workload, path: str | Path) -> None:
    if w.agents is None and not w.meta:
        save_jobs(w.jobs, path)
        return
    out = {**w.meta}
    if w.agents is not None:
        out["arrival"] = {**out.get("arrival", {}), "mode": "closed_loop", "agents": w.agents}
    out["jobs"] = [asdict(j) for j in w.jobs]
    Path(path).write_text(json.dumps(out, indent=1) + "\n")


def _parse_jobs(raw: list[dict]) -> list[Job]:
    return [Job(job_id=j["job_id"], arrival_s=j["arrival_s"], turns=[Turn(**t) for t in j["turns"]])
            for j in raw]


def save_jobs(jobs: list[Job], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(j) for j in jobs], indent=1))


def load_jobs(path: str | Path) -> list[Job]:
    return load_workload(path).jobs


def synthetic_jobs(
    num_jobs: int,
    jobs_per_second: float,
    turns_per_job: tuple[int, int] = (5, 15),
    first_input_tokens: tuple[int, int] = (1500, 3000),
    tool_output_tokens: tuple[int, int] = (100, 800),
    output_tokens: tuple[int, int] = (50, 300),
    tool_seconds_mean: float = 2.0,
    seed: int = 0,
) -> list[Job]:
    """Make a synthetic agent workload.

    Arrivals follow a Poisson process (random gaps with mean 1/jobs_per_second),
    a common model for independent job arrivals. Tool times are drawn from an
    exponential distribution, a placeholder until we load real SWE-Bench or BFCL
    traces. The default ranges are guesses, not numbers from the paper.
    """
    rng = random.Random(seed)
    jobs: list[Job] = []
    t = 0.0
    for i in range(num_jobs):
        t += rng.expovariate(jobs_per_second)
        n_turns = rng.randint(*turns_per_job)
        turns = []
        for k in range(n_turns):
            new_in = rng.randint(*first_input_tokens) if k == 0 else rng.randint(*tool_output_tokens)
            last = k == n_turns - 1
            turns.append(
                Turn(
                    new_input_tokens=new_in,
                    output_tokens=rng.randint(*output_tokens),
                    tool_seconds=0.0 if last else rng.expovariate(1.0 / tool_seconds_mean),
                )
            )
        jobs.append(Job(job_id=f"job-{i:04d}", arrival_s=round(t, 3), turns=turns))
    return jobs
