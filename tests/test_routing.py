"""Client-side routing over two fake servers, and the per-server metrics that come with it."""

import asyncio
import json
import socket
import sys

import pytest
from aiohttp import web

from kvlease.bench import run, serve
from kvlease.bench.fake_server import make_app
from kvlease.bench.metrics import summarize
from kvlease.bench.replay import replay
from kvlease.bench.routing import Router, parse_servers
from kvlease.bench.server_metrics import combine, combine_samples
from kvlease.bench.workload import Job, Turn

HITS = (30, 100)      # cached tokens each fake server claims per turn
OFFSET = (5000, 700)  # counter values from before the run


def _jobs(n, turns=4):
    return [Job(f"job-{i:04d}", 0.0, [Turn(200, 5 + 3 * (i % 3), 0.0 if k == turns - 1 else 0.005)
                                      for k in range(turns)]) for i in range(n)]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _with_two(body):
    """Run body(urls, seen, resets) against two fake servers with counters like vLLM's."""
    seen, resets, runners, urls = ([], []), [0, 0], [], []
    for i in range(2):
        app = make_app(0.001, 0.5, 8, seen[i])

        async def metrics(_req, i=i):
            queries = OFFSET[i] + sum(len(m["content"].split()) for b in seen[i] for m in b["messages"])
            return web.Response(text=f"vllm:prefix_cache_queries_total {queries}\n"
                                     f"vllm:prefix_cache_hits_total {OFFSET[i] / 2 + HITS[i] * len(seen[i])}\n"
                                     f"vllm:num_preemptions_total {i + len(seen[i])}\n"
                                     f"vllm:num_requests_waiting {i + 1}\n"
                                     f"vllm:kv_cache_usage_perc {0.25 * (i + 1)}\n")

        async def reset(_req, i=i):
            resets[i] += 1
            return web.json_response({"success": True})

        app.router.add_get("/metrics", metrics)
        app.router.add_post("/reset_prefix_cache", reset)
        runner, port = web.AppRunner(app), _port()
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        runners.append(runner)
        urls.append(f"http://localhost:{port}")
    try:
        return await body(urls, seen, resets)
    finally:
        for r in runners:
            await r.cleanup()


def _replay(tmp_path, route, jobs, agents):
    async def body(urls, seen, _resets):
        recs, server = await replay(jobs, urls, "m", tmp_path / "r.jsonl", agents=agents, route=route,
                                    sample_interval_s=0.02)
        return recs, server, seen, urls
    return asyncio.run(_with_two(body))


def _jobs_seen(bodies):
    return {b["user"] for b in bodies}


def test_round_robin_alternates(tmp_path):
    recs, server, seen, _ = _replay(tmp_path, "round-robin", _jobs(6), 3)
    assert all(r.error is None for r in recs) and len(recs) == 24
    in_order = [r.server for r in sorted(recs, key=lambda r: r.ready_s)]
    assert in_order == [0, 1] * 12
    assert [len(s) for s in seen] == [12, 12]  # what the servers saw, not just what we recorded
    assert sum(s["turns_moved_in"] for s in server["servers"]) > 0


def test_sticky_never_moves_a_job(tmp_path):
    recs, server, seen, _ = _replay(tmp_path, "sticky", _jobs(12), 6)
    assert all(r.error is None for r in recs) and len(recs) == 48
    for i in range(2):
        assert {b["user"] for b in seen[i]} == {r.job_id for r in recs if r.server == i}
    assert _jobs_seen(seen[0]) and _jobs_seen(seen[1])
    assert not _jobs_seen(seen[0]) & _jobs_seen(seen[1])
    assert [s["turns_moved_in"] for s in server["servers"]] == [0, 0]


def test_counters_sum_and_split_matches_what_servers_saw(tmp_path):
    _, server, seen, urls = _replay(tmp_path, "sticky", _jobs(7), 3)
    a, b = server["servers"]
    n = [len(s) for s in seen]
    assert [s["delta"]["prefix_cache_hits"] for s in (a, b)] == [HITS[0] * n[0], HITS[1] * n[1]]
    for k in ("prefix_cache_queries", "prefix_cache_hits", "preemptions"):
        assert server["delta"][k] == a["delta"][k] + b["delta"][k] > 0
    # The total rate is weighted by tokens, not the average of the two rates.
    assert server["prefix_cache_hit_rate"] == server["delta"]["prefix_cache_hits"] / server["delta"]["prefix_cache_queries"]
    assert a["prefix_cache_hit_rate"] == a["delta"]["prefix_cache_hits"] / a["delta"]["prefix_cache_queries"]
    assert a["prefix_cache_hit_rate"] < server["prefix_cache_hit_rate"] < b["prefix_cache_hit_rate"]
    assert [s["turns"] for s in (a, b)] == n and a["turn_share"] == n[0] / 28
    assert a["jobs_started"] + b["jobs_started"] == 7
    assert server["during"]["requests_waiting"]["mean"] == 3 and server["during"]["kv_cache_usage"]["peak"] == 0.5
    s = summarize(tmp_path / "r.jsonl")["server"]
    assert s["route"] == "sticky" and [x["url"] for x in s["servers"]] == urls
    assert s["servers"][1]["prefix_cache_hits"] == HITS[1] * n[1]


def test_sticky_first_turn_goes_to_fewest_active_jobs():
    r = Router(["a", "b"], "sticky")
    assert [r.pick(j) for j in ("j0", "j1", "j2")] == [0, 1, 0]
    r.job_done("j0")
    r.job_done("j2")
    assert r.pick("j1") == 1  # still where it started
    assert [r.pick(j) for j in ("j3", "j4", "j5")] == [0, 0, 1]


def test_failed_job_stops_counting_as_active(tmp_path, monkeypatch):
    made = []

    class Spy(Router):
        def __init__(self, *a):
            super().__init__(*a)
            made.append(self)
    monkeypatch.setattr("kvlease.bench.replay.Router", Spy)
    dead = [f"http://127.0.0.1:{_port()}" for _ in range(2)]
    recs, server = asyncio.run(replay(_jobs(4), dead, "m", tmp_path / "r.jsonl", agents=2, route="sticky"))
    assert len(recs) == 4 and all(r.error for r in recs) and server is None
    assert made[0]._home == {}


def test_one_server_reports_as_before(tmp_path):
    async def body(urls, _seen, _resets):
        return await replay(_jobs(3), urls[0], "m", tmp_path / "r.jsonl", agents=2)
    recs, server = asyncio.run(_with_two(body))
    assert all(r.server is None for r in recs)
    assert set(server) == {"before", "after", "delta", "prefix_cache_hit_rate", "total_hit_rate", "during", "samples"}
    assert "servers" not in summarize(tmp_path / "r.jsonl")["server"]


def test_bad_server_lists_are_rejected():
    assert parse_servers("http://a:1/, http://b:2") == ["http://a:1", "http://b:2"]
    for urls, route in ((["a", "b"], None), (["a", "a"], "sticky"), ([], None), (["a", "b"], "random")):
        with pytest.raises(ValueError):
            Router(urls, route)


def test_combine_sums_counters_and_keeps_the_fullest_server():
    assert combine([{"preemptions": 1.0, "kv_cache_usage": 0.9}, {"preemptions": 2.0, "kv_cache_usage": 0.4}]) == {
        "preemptions": 3.0, "kv_cache_usage": 0.9}
    assert combine_samples([[{"t_s": 1, "requests_waiting": 2, "kv_cache_usage": None}],
                            [{"t_s": 1, "requests_waiting": 3, "kv_cache_usage": 0.4}]]) == [
        {"t_s": 1, "requests_waiting": 5, "kv_cache_usage": 0.4}]


def test_run_script_with_two_servers(tmp_path, monkeypatch, capsys):
    """run.py end to end: checks both servers, resets both, records the route and both states."""
    cfg = {"name": "pair", "model": "m", "port": 1, "gpu_memory_utilization": 0.45, "num_gpu_blocks": 1024,
           "max_model_len": 8192, "workload": "configs/smoke.json"}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(serve, "RESULTS", tmp_path)

    async def body(urls, _seen, resets):
        for u in urls:
            port = int(u.rsplit(":", 1)[1])
            serve.state_path(port).write_text(json.dumps({
                "server": serve.server_settings({**cfg, "port": port}), "cmd": ["vllm"], "env": {},
                "kv_cache": {"kv_blocks": 1024, "num_gpu_blocks_reported": 1024}}))
        monkeypatch.setattr(sys, "argv", [
            "run", str(tmp_path / "c.json"), "--agents", "4", "--total-jobs", "4", "--pause-seed", "4",
            "--like", str(_tiny_trace(tmp_path)), "--servers", ",".join(urls), "--route", "round-robin",
            "--sample-interval", "0.05", "--out", str(tmp_path / "out.jsonl")])
        await asyncio.to_thread(run.main)
        return urls, resets
    urls, resets = asyncio.run(_with_two(body))
    assert resets == [1, 1]
    rec = json.loads((tmp_path / "out.jsonl").read_text().splitlines()[-1])
    assert rec["name"] == "pair-round-robin" and rec["route"] == "round-robin"
    assert [s["url"] for s in rec["servers"]] == urls
    text = capsys.readouterr().out
    assert all(u in text for u in urls) and "turns moved in" in text

    monkeypatch.setattr(sys, "argv", ["run", str(tmp_path / "c.json"), "--servers", f"{urls[0]},http://localhost:9",
                                      "--route", "sticky", "--out", str(tmp_path / "no.jsonl")])
    with pytest.raises(SystemExit, match="no server state for port 9"):
        run.main()


def _tiny_trace(tmp_path):
    p = tmp_path / "like.json"
    p.write_text(json.dumps([{"job_id": "x", "arrival_s": 0, "turns": [
        {"new_input_tokens": 50, "output_tokens": 5, "tool_seconds": 0.01},
        {"new_input_tokens": 20, "output_tokens": 5, "tool_seconds": 0.0}]}]))
    return p
