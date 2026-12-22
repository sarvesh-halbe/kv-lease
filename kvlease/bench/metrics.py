"""Summarize a replay run (the JSONL written by replay.py).

Definitions (all times in seconds):
  job completion time (JCT) = last turn finished - job arrived.
      Includes tool time, because that is what an agent user waits for.
      This is the main metric.
  serving time per job = JCT - total tool time. The part the server is
      responsible for: queueing + prefill + decode across all turns.
  TTFT (time to first token) per turn = first token arrived - agent was ready.
      Includes queueing, so it grows when evicted caches must be recomputed
      or when returning agents wait behind new ones.
  throughput = completed jobs / (last finish - first arrival).
  in-flight agents = jobs started and not yet finished (tool pauses included),
      as a peak and a time-weighted mean over the run. In closed loop this
      should sit at N until the job queue runs dry; all_in_flight_fraction is
      the share of run time with all N agents busy (the rest is ramp-down).
  in-flight requests = turns sent and not yet answered: what the server holds.

Usage:
    python -m kvlease.bench.metrics results/run.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100). Simple and well defined for small n."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, math.ceil(p / 100 * len(s)) - 1)
    return s[k]


def in_flight(spans: list[tuple[float, float]], n: int | None = None) -> dict | None:
    """Peak and time-weighted mean of how many (start, end) spans overlap.

    With n, also the fraction of the time at least n spans overlap.
    """
    if not spans:
        return None
    # At equal times, ends sort before starts: a job that starts exactly as
    # another ends does not count as two in flight.
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
    t0, t_end = events[0][0], events[-1][0]
    level = peak = 0
    area = full = 0.0
    last_t = t0
    for t, d in events:
        area += level * (t - last_t)
        if n is not None and level >= n:
            full += t - last_t
        level, last_t = level + d, t
        peak = max(peak, level)
    span = t_end - t0
    out = {"peak": peak, "mean": area / span if span > 0 else float(peak)}
    if n is not None:
        out["n"] = n
        out["all_in_flight_fraction"] = full / span if span > 0 else float(peak >= n)
    return out


def first_turn_hit_rate(rows: list[dict]) -> float | None:
    """Share of first-turn prompt tokens served from the prefix cache.

    A job's first turn has never been seen before, so after a cache reset with
    a fresh seed this should be near zero (only the shared system prompt can
    hit). A high value means the cache was not clean. None if the server did
    not report cached tokens.
    """
    first = [r for r in rows if r["turn"] == 0 and r.get("cached_tokens") is not None and r["prompt_tokens"]]
    if not first:
        return None
    return sum(r["cached_tokens"] for r in first) / sum(r["prompt_tokens"] for r in first)


def prefill_tokens(rows: list[dict]) -> dict | None:
    """Prompt tokens the server reported, how many came from its prefix cache, and the rest it computed."""
    done = [r for r in rows if r.get("prompt_tokens") is not None and r.get("cached_tokens") is not None]
    if not done:
        return None
    prompt = sum(r["prompt_tokens"] for r in done)
    cached = sum(r["cached_tokens"] for r in done)
    return {"prompt": prompt, "cached": cached, "computed": prompt - cached}


def summarize(path: str | Path) -> dict:
    lines = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    rows = [r for r in lines if "record" not in r]  # turn records
    server = next((r for r in lines if r.get("record") == "server_metrics"), None)
    run = next((r for r in lines if r.get("record") == "run"), None)
    by_job: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_job[r["job_id"]].append(r)

    jct, serving, ttft = [], [], []
    failed = 0
    for job_rows in by_job.values():
        job_rows.sort(key=lambda r: r["turn"])
        complete = len(job_rows) == job_rows[0]["num_turns"] and all(r["error"] is None for r in job_rows)
        for r in job_rows:
            if r["first_token_s"] is not None:
                ttft.append(r["first_token_s"] - r["ready_s"])
        if not complete:
            failed += 1
            continue
        j = job_rows[-1]["done_s"] - job_rows[0]["ready_s"]
        tools = sum(r["tool_seconds"] for r in job_rows)
        jct.append(j)
        serving.append(j - tools)

    job_spans = [(min(r["ready_s"] for r in rs), max(r["done_s"] or r["ready_s"] for r in rs))
                 for rs in by_job.values()]
    request_spans = [(r["ready_s"], r["done_s"]) for r in rows if r["done_s"] is not None]

    # N for closed-loop runs: from the run record, else from the agent ids on turn records.
    n_agents = ((run or {}).get("arrival") or {}).get("agents")
    if n_agents is None and any(r.get("agent") is not None for r in rows):
        n_agents = max(r["agent"] for r in rows if r.get("agent") is not None) + 1

    starts = [min(r["ready_s"] for r in rs) for rs in by_job.values()]
    ends = [r["done_s"] for r in rows if r["done_s"] is not None]
    span = (max(ends) - min(starts)) if ends else float("nan")

    def stats(xs: list[float]) -> dict:
        return {"mean": sum(xs) / len(xs) if xs else float("nan"),
                "p50": percentile(xs, 50), "p95": percentile(xs, 95), "p99": percentile(xs, 99),
                "max": max(xs) if xs else float("nan")}

    return {
        "jobs": len(by_job), "completed": len(jct), "failed": failed, "turns": len(rows),
        "jct_s": stats(jct), "serving_s_per_job": stats(serving), "ttft_s": stats(ttft),
        "throughput_jobs_per_s": len(jct) / span if span and span > 0 else float("nan"),
        "first_turn_prefix_hit_rate": first_turn_hit_rate(rows),
        "prefill_tokens": prefill_tokens(rows),
        "in_flight_agents": in_flight(job_spans, n_agents),
        "in_flight_requests": in_flight(request_spans),
        "server": None if server is None or "delta" not in server else {
            **server["delta"], "prefix_cache_hit_rate": server["prefix_cache_hit_rate"],
            # Results from before CPU offloading have only GPU hits.
            "total_hit_rate": server.get("total_hit_rate", server["prefix_cache_hit_rate"]),
            "during": server.get("during"),
            # Client-side routing: the totals above cover all servers, these are per server.
            **({} if "servers" not in server else {"route": server["route"], "servers": [
                {**{k: s[k] for k in ("url", "turns", "turn_share", "jobs_started", "turns_moved_in",
                                      "prefix_cache_hit_rate", "total_hit_rate", "during")}, **s["delta"]}
                for s in server["servers"]]})},
        "run": None if run is None else {
            "seed": run["seed"], **run["server"], "kv_blocks": run["kv_cache"]["kv_blocks"]},
    }


def main() -> None:
    print(json.dumps(summarize(sys.argv[1]), indent=2))


if __name__ == "__main__":
    main()
