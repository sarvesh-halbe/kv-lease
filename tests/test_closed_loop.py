"""Closed-loop replay: N agents pull jobs from one shared queue, never more than N in flight."""

import asyncio
import json
import socket

import pytest
from aiohttp import web

from kvlease.bench.fake_server import make_app
from kvlease.bench.metrics import summarize
from kvlease.bench.replay import replay
from kvlease.bench.workload import Job, Turn, Workload, load_workload, save_workload


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _jobs(n, slow=()):
    # Two turns each. Jobs in `slow` decode far longer. arrival_s is deliberately late to prove it's ignored.
    return [Job(f"job-{i:04d}", 99.0, [Turn(20, 80 if i in slow else 5, 0.01), Turn(10, 5, 0.0)])
            for i in range(n)]


async def _run(jobs, agents, tmp_path):
    port = _free_port()
    runner = web.AppRunner(make_app(prefill_ms_per_token=0.01, decode_ms_per_token=1.0, max_concurrent=8))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        recs, _ = await replay(jobs, f"http://127.0.0.1:{port}", "fake-model", tmp_path / "r.jsonl",
                               agents=agents)
    finally:
        await runner.cleanup()
    return recs


def _spans(recs):
    spans = {}
    for r in recs:
        s = spans.setdefault(r.job_id, {"agent": r.agent, "start": float("inf"), "end": 0.0})
        s["start"], s["end"] = min(s["start"], r.ready_s), max(s["end"], r.done_s)
    return spans


def test_agents_pull_from_shared_queue(tmp_path):
    # job-0000 is slow, so agent 0 is busy with it while agent 1 works through the rest of the queue.
    jobs = _jobs(6, slow={0})
    recs = asyncio.run(_run(jobs, 2, tmp_path))

    assert all(r.error is None for r in recs) and len(recs) == 12
    spans = _spans(recs)
    assert sorted(spans) == [j.job_id for j in jobs]  # every job ran exactly once
    assert spans["job-0000"]["start"] < 1.0           # arrival_s=99 was ignored

    # Jobs leave the queue in order.
    starts = [spans[j.job_id]["start"] for j in jobs]
    assert starts == sorted(starts)

    # Whoever finishes first takes the next job: the fast agent does most of the work.
    by_agent = {}
    for jid, s in spans.items():
        by_agent.setdefault(s["agent"], []).append(jid)
    assert set(by_agent) == {0, 1}
    assert len(by_agent[spans["job-0000"]["agent"]]) < len(by_agent[1 - spans["job-0000"]["agent"]])

    # Each agent's jobs run back to back, with no gap.
    for ids in by_agent.values():
        ids.sort(key=lambda j: spans[j]["start"])
        for prev, cur in zip(ids, ids[1:]):
            assert spans[prev]["end"] <= spans[cur]["start"] < spans[prev]["end"] + 0.05

    s = summarize(tmp_path / "r.jsonl")["in_flight_agents"]
    assert s["peak"] == 2 and s["n"] == 2  # N read from the agent ids
    assert 0.5 < s["all_in_flight_fraction"] <= 1.0


def test_more_agents_than_jobs(tmp_path):
    recs = asyncio.run(_run(_jobs(2), 5, tmp_path))
    assert len({r.job_id for r in recs}) == 2 and all(r.error is None for r in recs)


def test_workload_roundtrip_and_validation(tmp_path):
    jobs = _jobs(4)
    w = Workload(jobs=jobs, agents=2, meta={"arrival": {"mode": "closed_loop", "agents": 2},
                                            "generator": {"seed": 3}})
    p = tmp_path / "w.json"
    save_workload(w, p)
    back = load_workload(p)
    assert back.agents == 2 and back.jobs == jobs and back.meta["generator"] == {"seed": 3}

    raw = json.loads(p.read_text())
    raw["arrival"]["agents"] = 0
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="agents >= 1"):
        load_workload(p)

    raw["arrival"]["agents"] = 2
    raw["jobs"][1]["job_id"] = raw["jobs"][0]["job_id"]
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unique"):
        load_workload(p)


def test_bare_list_is_open_loop(tmp_path):
    p = tmp_path / "w.json"
    save_workload(Workload(jobs=_jobs(2)), p)
    assert isinstance(json.loads(p.read_text()), list)
    w = load_workload(p)
    assert w.agents is None and w.meta["arrival"]["mode"] == "open_loop"
