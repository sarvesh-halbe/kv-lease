"""Closed-loop replay: each agent runs its own jobs back to back, never more than N in flight."""

import asyncio
import json
import socket

import pytest
from aiohttp import web

from kvlease.bench.fake_server import make_app
from kvlease.bench.replay import replay
from kvlease.bench.workload import Job, Turn, Workload, load_workload, save_workload


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _jobs(n):
    # Two turns each, with a short tool pause; arrival_s is deliberately late to prove it's ignored.
    return [Job(f"job-{i:04d}", 99.0, [Turn(20, 5, 0.02), Turn(10, 5, 0.0)]) for i in range(n)]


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


def test_agents_run_their_jobs_back_to_back(tmp_path):
    jobs = _jobs(6)
    agents = [["job-0000", "job-0002", "job-0004"], ["job-0001", "job-0003", "job-0005"]]
    recs = asyncio.run(_run(jobs, agents, tmp_path))

    assert all(r.error is None for r in recs) and len(recs) == 12
    spans = {}
    for r in recs:
        s = spans.setdefault(r.job_id, [r.agent, float("inf"), 0.0])
        s[1], s[2] = min(s[1], r.ready_s), max(s[2], r.done_s)
    for a, ids in enumerate(agents):
        assert all(spans[j][0] == a for j in ids)
        # Each job starts right after the agent's previous job ends (no arrival wait, no gap).
        for prev, cur in zip(ids, ids[1:]):
            assert spans[prev][2] <= spans[cur][1] < spans[prev][2] + 0.05
    assert spans["job-0000"][1] < 1.0  # arrival_s=99 was ignored
    # Never more than 2 jobs in flight.
    events = sorted([(s[1], 1) for s in spans.values()] + [(s[2], -1) for s in spans.values()],
                    key=lambda e: (e[0], e[1]))
    level = peak = 0
    for _, d in events:
        level += d
        peak = max(peak, level)
    assert peak == 2

    from kvlease.bench.metrics import summarize
    agents_in_flight = summarize(tmp_path / "r.jsonl")["in_flight_agents"]
    assert agents_in_flight["peak"] == 2 and 1.5 < agents_in_flight["mean"] <= 2.0


def test_workload_roundtrip_and_validation(tmp_path):
    jobs = _jobs(4)
    w = Workload(jobs=jobs, agents=[["job-0000", "job-0001"], ["job-0002", "job-0003"]],
                 meta={"arrival": {"mode": "closed_loop", "agents": 2, "jobs_per_agent": 2},
                       "generator": {"seed": 3}})
    p = tmp_path / "w.json"
    save_workload(w, p)
    back = load_workload(p)
    assert back.agents == w.agents and back.jobs == jobs and back.meta["generator"] == {"seed": 3}

    raw = json.loads(p.read_text())
    raw["agents"] = [["job-0000"], ["job-0002", "job-0003"]]  # job-0001 never runs
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="exactly once"):
        load_workload(p)


def test_bare_list_is_open_loop(tmp_path):
    p = tmp_path / "w.json"
    save_workload(Workload(jobs=_jobs(2)), p)
    assert isinstance(json.loads(p.read_text()), list)
    w = load_workload(p)
    assert w.agents is None and w.meta["arrival"]["mode"] == "open_loop"
