"""Replay an agent workload against an OpenAI-compatible server.

Each job runs as its own asyncio task, so many agents are "in flight" at once,
like real agents sharing one serving deployment. For each turn the task:

  1. sends the whole conversation so far (streaming), with max_tokens set to
     the turn's output length,
  2. records when it sent, when the first token arrived, and when it finished,
  3. appends the model's actual answer plus the next tool output to the
     conversation,
  4. sleeps for the tool's duration, then goes to the next turn.

Appending the model's *actual* answer matters: the next prompt then starts
with exactly the tokens the server already has in its KV cache, so the server
can reuse that cache if it kept it.

In closed-loop mode (agents=N), all jobs sit in one shared queue in workload
order, and each of N agent tasks takes the next job the moment its previous
job finishes, until the queue is empty. arrival_s is ignored.

The URL can point at the fake server (tests), one vLLM instance, or a router.
--servers URL1,URL2 with --route round-robin|sticky routes here in the client
instead (routing.py); each turn then records the index of the server it used.

Usage:
    python -m kvlease.bench.replay --url http://localhost:8000 \
        --workload configs/smoke.json --out results/smoke.jsonl
    python -m kvlease.bench.replay --servers http://localhost:8001,http://localhost:8002 \
        --route sticky --workload configs/smoke.json --out results/smoke-sticky.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp

from kvlease.bench import server_metrics
from kvlease.bench.routing import ROUTES, Router, load_split, parse_servers
from kvlease.bench.workload import Job, load_workload, synthetic_jobs

# A small word list used to build filler text. With Llama tokenizers most of
# these are one token each when preceded by a space, so N words is roughly N
# tokens. This is an approximation; exact token counts come from the server's
# usage field, which we record.
_WORDS = (
    "the of and to in is for on that with as by at from it be this are was or an "
    "file code test line error value function return call output input data run"
).split()


def filler_text(n_tokens: int, rng: random.Random, tag: str) -> str:
    # The tag (job id + turn) at the start makes each job's text unique, so two
    # jobs never share a prefix by accident and confuse cache-hit numbers.
    return f"[{tag}] " + " ".join(rng.choice(_WORDS) for _ in range(max(n_tokens - 4, 1)))


@dataclass
class TurnRecord:
    job_id: str
    turn: int
    num_turns: int
    ready_s: float  # agent ready to send (after arrival or after the tool finished)
    first_token_s: float | None
    done_s: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    requested_output_tokens: int
    tool_seconds: float
    error: str | None = None
    # Prompt tokens served from the prefix cache (vLLM, with --enable-prompt-tokens-details).
    cached_tokens: int | None = None
    # Which closed-loop agent ran this job; None in open loop.
    agent: int | None = None
    # Index into the server list of the server that handled this turn; None with one server.
    server: int | None = None


async def _one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    job_id: str,
    is_last_step: bool = False,
) -> tuple[str, float | None, dict | None]:
    """Send one streaming chat request. Returns (text, first_token_time, usage)."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        # vLLM-specific: generate exactly max_tokens so output length matches
        # the trace instead of depending on when the model chooses to stop.
        "ignore_eos": True,
        "min_tokens": max_tokens,
        # Identifies the agent. A session-aware router can use this.
        "user": job_id,
        # Job labels for our vLLM fork's KV pin (--kv-pin-ttl); stock vLLM
        # passes them through as extra args and ignores them.
        "vllm_xargs": {"job_id": job_id, "is_last_step": int(is_last_step)},
    }
    headers = {"X-Session-Id": job_id}
    first_token_s = None
    usage = None
    parts: list[str] = []
    async with session.post(f"{url}/v1/chat/completions", json=body, headers=headers) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        # Server-sent events: lines like "data: {...}" ending with "data: [DONE]".
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    if first_token_s is None:
                        first_token_s = time.monotonic()
                    parts.append(piece)
    return "".join(parts), first_token_s, usage


async def run_job(
    job: Job,
    session: aiohttp.ClientSession,
    router: Router,
    model: str,
    t0: float,
    records: list[TurnRecord],
    seed: int,
    agent: int | None = None,
) -> None:
    try:
        await _run_turns(job, session, router, model, t0, records, seed, agent)
    finally:
        router.job_done(job.job_id)


async def _run_turns(
    job: Job, session: aiohttp.ClientSession, router: Router, model: str, t0: float,
    records: list[TurnRecord], seed: int, agent: int | None,
) -> None:
    rng = random.Random(f"{seed}-{job.job_id}")
    if agent is None:  # open loop: wait for this job's arrival time
        await asyncio.sleep(max(0.0, t0 + job.arrival_s - time.monotonic()))

    messages: list[dict] = [
        {"role": "system", "content": "You are a software engineering agent."},
        {"role": "user", "content": filler_text(job.turns[0].new_input_tokens, rng, f"{job.job_id} t0")},
    ]
    for k, turn in enumerate(job.turns):
        if k > 0:
            # Tool output from the previous turn's action becomes new input.
            messages.append(
                {"role": "user", "content": filler_text(turn.new_input_tokens, rng, f"{job.job_id} t{k}")}
            )
        ready = time.monotonic()
        server = router.pick(job.job_id)
        rec = TurnRecord(
            job_id=job.job_id, turn=k, num_turns=len(job.turns), ready_s=ready - t0,
            first_token_s=None, done_s=None, prompt_tokens=None, completion_tokens=None,
            requested_output_tokens=turn.output_tokens, tool_seconds=turn.tool_seconds, agent=agent,
            server=server if len(router.urls) > 1 else None,
        )
        try:
            text, ft, usage = await _one_request(session, router.urls[server], model, messages, turn.output_tokens,
                                                 job.job_id, is_last_step=k == len(job.turns) - 1)
            rec.done_s = time.monotonic() - t0
            rec.first_token_s = None if ft is None else ft - t0
            if usage:
                rec.prompt_tokens = usage.get("prompt_tokens")
                rec.completion_tokens = usage.get("completion_tokens")
                rec.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        except Exception as e:  # record and stop this job; one failure shouldn't kill the run
            rec.error = repr(e)[:300]
            records.append(rec)
            return
        records.append(rec)
        messages.append({"role": "assistant", "content": text})
        if turn.tool_seconds > 0:
            await asyncio.sleep(turn.tool_seconds)  # the "tool call"


async def run_agent(
    agent: int, queue: deque[Job], session: aiohttp.ClientSession, router: Router, model: str,
    t0: float, records: list[TurnRecord], seed: int,
) -> None:
    """Closed loop: take the next job from the shared queue as soon as the last one ends."""
    # Safe without a lock: asyncio is single-threaded, and nothing awaits between check and pop.
    while queue:
        job = queue.popleft()
        await run_job(job, session, router, model, t0, records, seed, agent=agent)


async def replay(
    jobs: list[Job], url: str | list[str], model: str, out_path: str | Path, seed: int = 0,
    timeout_s: float = 3600, sample_interval_s: float = 1.0,
    agents: int | None = None, route: str | None = None,
) -> tuple[list[TurnRecord], dict | None]:
    """Run the jobs. Returns (turn records, server-metrics diff or None).

    agents=None runs open loop (each job at its arrival_s); agents=N runs N
    closed-loop agents pulling from one queue of the jobs, in list order.
    url can be a list of servers; route then picks one per turn, and the
    server-metrics diff is the total, with each server's own under "servers".
    """
    router = Router([url] if isinstance(url, str) else url, route)
    urls = router.urls
    records: list[TurnRecord] = []
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    # limit=0: no client-side cap on open connections, so the client never
    # becomes the queue. Queueing must happen in the server, where we measure it.
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        before = await asyncio.gather(*(server_metrics.scrape(session, u) for u in urls))
        t0 = time.monotonic()
        stop = asyncio.Event()
        sampler = None
        if all(b is not None for b in before) and sample_interval_s > 0:
            sampler = asyncio.create_task(server_metrics.sample_servers(session, urls, sample_interval_s, stop, t0))
        if agents is None:
            await asyncio.gather(*(run_job(j, session, router, model, t0, records, seed) for j in jobs))
        else:
            queue = deque(jobs)
            await asyncio.gather(*(run_agent(i, queue, session, router, model, t0, records, seed)
                                   for i in range(agents)))
        stop.set()
        samples = await sampler if sampler else [[] for _ in urls]
        after = await asyncio.gather(*(server_metrics.scrape(session, u) for u in urls))
    server = server_report(before, after, samples, sample_interval_s)
    if server is not None and len(urls) > 1:
        server["route"] = route
        for s, u, split in zip(server["servers"], urls, load_split(records, len(urls))):
            s.update(url=u, **split)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in sorted(records, key=lambda r: (r.job_id, r.turn)):
            f.write(json.dumps(asdict(r)) + "\n")
        # One last line, marked by "record", holds the server-side diff for the whole run.
        f.write(json.dumps({"record": "server_metrics", **(server or {"error": "no /metrics"})}) + "\n")
    return records, server


def server_report(before: list, after: list, samples: list[list[dict]], interval_s: float) -> dict | None:
    """The run's server metrics: the total over all servers and, if there are
    several, each one's own under "servers". None if any scrape failed."""
    if any(m is None for m in (*before, *after)):
        return None

    def report(b: dict, a: dict, xs: list[dict]) -> dict:
        d = server_metrics.diff(b, a)
        d["during"] = server_metrics.summarize_samples(xs, interval_s)
        d["samples"] = xs  # small: one entry per second of run
        return d

    each = [report(*x) for x in zip(before, after, samples)]
    if len(each) == 1:
        return each[0]
    total = report(server_metrics.combine(before), server_metrics.combine(after),
                   server_metrics.combine_samples(samples))
    return {**total, "servers": each}


def print_server_split(server: dict | None) -> None:
    """One line per server: its share of the load and its own hit rate."""
    for s in (server or {}).get("servers", []):
        d, rate, dur = s["delta"], s["total_hit_rate"], s["during"]
        waiting = dur and dur["requests_waiting"]
        print(f"  {s['url']}: {s['turns']} turns ({s['turn_share']:.0%}), {s['jobs_started']} jobs started,"
              f" {s['turns_moved_in']} turns moved in; hit rate {'n/a' if rate is None else f'{rate:.1%}'},"
              f" prefill {d['prefix_cache_queries'] - d['prefix_cache_hits'] - d['cpu_hits']:.0f} tokens,"
              f" preemptions {d['preemptions']:.0f}"
              + (f", waiting mean {waiting['mean']:.2f}" if waiting else ""))


def print_server_metrics(server: dict | None) -> None:
    if server is None:
        print("server metrics: none (no /metrics at this URL)")
    else:
        d, rate = server["delta"], server["prefix_cache_hit_rate"]
        print(f"server metrics this run: prefix-cache hits {d['prefix_cache_hits']:.0f}"
              f" / queries {d['prefix_cache_queries']:.0f} tokens"
              f" (hit rate {'n/a' if rate is None else f'{rate:.1%}'}),"
              f" preemptions {d['preemptions']:.0f}, waiting delta {d['requests_waiting']:+.0f}")
        if d.get("offload_store_bytes") is not None:
            print(f"CPU offload this run: stored {d['offload_store_bytes'] / 2**30:.2f} GiB,"
                  f" loaded {(d['offload_load_bytes'] or 0) / 2**30:.2f} GiB;"
                  f" CPU hits {d['cpu_hits']:.0f} tokens, GPU + CPU hit rate {server['total_hit_rate']:.1%}")
        if d.get("kv_pin_created") is not None:
            print(f"KV pins this run: created {d['kv_pin_created']:.0f}, reused {d['kv_pin_reused']:.0f};"
                  f" released on expiry {d['kv_pin_released_expired']:.0f},"
                  f" under pressure {d['kv_pin_released_pressure']:.0f},"
                  f" by the next turn {d['kv_pin_released_next_turn']:.0f}")
            if d.get("kv_pin_hit_tokens") is not None:
                pinned = d["kv_pin_hit_tokens"]
                print(f"prefix-cache hit tokens from pinned blocks {pinned:.0f},"
                      f" from unpinned blocks {d['prefix_cache_hits'] - pinned:.0f}")
            if d.get("kv_pin_skipped_cost") is not None:
                print(f"adaptive TTL: skipped {d['kv_pin_skipped_cost']:.0f} turns", end="")
                h = d.get("kv_pin_chosen_ttl")
                if h and h["count"]:
                    bins = ", ".join(f"<={le} s: {n:.0f}" for le, n in h["bins"].items())
                    print(f"; chosen T mean {h['sum'] / h['count']:.2f} s over {h['count']:.0f} pins ({bins})", end="")
                print()
        if d.get("kv_queue_wait_max_s") is not None:
            moved, aged = d.get("kv_reorder_moved"), d.get("kv_reorder_aged")
            order = "" if moved is None else f"queue reorder: moved {moved:.0f}, aged {aged:.0f}; "
            print(f"{order}longest queue wait {d['kv_queue_wait_max_s']:.2f} s")
        dur = server["during"]
        if dur:
            w, kv = dur["requests_waiting"], dur["kv_cache_usage"]
            parts = []
            if w:
                parts.append(f"waiting peak {w['peak']:.0f} mean {w['mean']:.2f}")
            if kv:
                parts.append(f"KV cache usage peak {kv['peak']:.1%} mean {kv['mean']:.1%}")
            print(f"during run ({dur['samples']} samples): " + ", ".join(parts))
        print_server_split(server)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--servers", help="URL1,URL2,...: route turns over these servers instead of --url")
    p.add_argument("--route", choices=ROUTES, help="with --servers: how to pick each turn's server")
    p.add_argument("--model", default="fake-model")
    p.add_argument("--workload", help="workload JSON (open or closed loop); omit to use --synthetic-jobs")
    p.add_argument("--synthetic-jobs", type=int, default=10)
    p.add_argument("--jobs-per-second", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/run.jsonl")
    p.add_argument("--sample-interval", type=float, default=1.0,
                   help="seconds between /metrics polls during the run; 0 turns sampling off")
    a = p.parse_args()
    if a.route and not a.servers:
        p.error("--route needs --servers")
    urls = parse_servers(a.servers) if a.servers else [a.url]
    try:
        Router(urls, a.route)
    except ValueError as e:
        p.error(str(e))
    if a.workload:
        w = load_workload(a.workload)
        jobs, agents = w.jobs, w.agents
    else:
        jobs, agents = synthetic_jobs(a.synthetic_jobs, a.jobs_per_second, seed=a.seed), None
    recs, server = asyncio.run(replay(jobs, urls, a.model, a.out, seed=a.seed,
                                      sample_interval_s=a.sample_interval, agents=agents, route=a.route))
    errors = sum(r.error is not None for r in recs)
    print(f"wrote {len(recs)} turn records for {len(jobs)} jobs to {a.out} ({errors} errors)")
    print_server_metrics(server)


if __name__ == "__main__":
    main()
