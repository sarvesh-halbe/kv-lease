"""End-to-end check of the replayer against the fake server (no GPU needed).

What we check, and why each matters later:
  - every turn of every job is recorded       -> no silently dropped requests
  - turns of one job never overlap in time    -> an agent waits for its answer
                                                 and its tool before the next turn
  - the gap between turns >= the tool time    -> tool time is really simulated
  - each prompt is longer than the previous   -> context grows, so cache reuse
                                                 is possible
  - with 1 server slot, requests queue        -> TTFT includes queueing delay
"""

import asyncio
import socket

import pytest
from aiohttp import web

from kvlease.bench.fake_server import make_app
from kvlease.bench.metrics import summarize
from kvlease.bench.replay import replay
from kvlease.bench.workload import Job, Turn, synthetic_jobs


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _run(jobs, tmp_path, max_concurrent, seen=None):
    port = _free_port()
    runner = web.AppRunner(make_app(prefill_ms_per_token=0.01, decode_ms_per_token=1.0,
                                    max_concurrent=max_concurrent, seen=seen))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        out = tmp_path / "run.jsonl"
        recs, _ = await replay(jobs, f"http://127.0.0.1:{port}", "fake-model", out)
    finally:
        await runner.cleanup()
    return recs, out


def test_turns_recorded_in_order_with_tool_gaps(tmp_path):
    jobs = synthetic_jobs(num_jobs=5, jobs_per_second=20, turns_per_job=(2, 4),
                          first_input_tokens=(50, 100), tool_output_tokens=(10, 30),
                          output_tokens=(5, 10), tool_seconds_mean=0.05, seed=1)
    recs, out = asyncio.run(_run(jobs, tmp_path, max_concurrent=8))

    assert all(r.error is None for r in recs)
    assert len(recs) == sum(len(j.turns) for j in jobs)
    by_job = {}
    for r in recs:
        by_job.setdefault(r.job_id, []).append(r)
    for rs in by_job.values():
        rs.sort(key=lambda r: r.turn)
        for prev, cur in zip(rs, rs[1:]):
            assert cur.ready_s >= prev.done_s + prev.tool_seconds - 0.01
            assert cur.prompt_tokens > prev.prompt_tokens
        for r in rs:
            assert r.ready_s <= r.first_token_s <= r.done_s
            assert r.completion_tokens == r.requested_output_tokens

    s = summarize(out)
    assert s["completed"] == 5 and s["failed"] == 0
    assert s["turns"] == len(recs)  # the server_metrics line is not counted as a turn
    assert s["server"] is None      # the fake server has no /metrics


def test_single_slot_server_causes_queueing(tmp_path):
    # Four one-turn jobs arrive together; each takes ~50 ms of decode.
    # With one slot they must run one after another, so the slowest waits ~150 ms.
    jobs = [Job(f"j{i}", 0.0, [Turn(new_input_tokens=20, output_tokens=50, tool_seconds=0.0)])
            for i in range(4)]
    recs, _ = asyncio.run(_run(jobs, tmp_path, max_concurrent=1))
    ttfts = sorted(r.first_token_s - r.ready_s for r in recs)
    assert ttfts[-1] > 0.12
    assert ttfts[0] < 0.05


def test_every_request_carries_job_labels(tmp_path):
    """job_id and is_last_step go to vLLM in vllm_xargs, for the fork's KV pin."""
    jobs = [Job(job_id="job-a", arrival_s=0.0, turns=[Turn(20, 3, 0.0), Turn(10, 3, 0.0), Turn(10, 3, 0.0)]),
            Job(job_id="job-b", arrival_s=0.0, turns=[Turn(20, 3, 0.0)])]
    seen = []
    asyncio.run(_run(jobs, tmp_path, max_concurrent=4, seen=seen))
    labels = sorted((b["vllm_xargs"]["job_id"], len(b["messages"]), b["vllm_xargs"]["is_last_step"])
                    for b in seen)
    # messages: system + user, then + assistant + user per later turn
    assert labels == [("job-a", 2, 0), ("job-a", 4, 0), ("job-a", 6, 1), ("job-b", 2, 1)]
