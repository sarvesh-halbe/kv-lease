"""Prefix-cache reset (with retry) and seed reuse detection."""

import asyncio
import json
import socket

import pytest
from aiohttp import web

from kvlease.bench.run import reset_prefix_cache, used_seeds


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _with_server(handler, body):
    app = web.Application()
    if handler is not None:
        app.router.add_post("/reset_prefix_cache", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        return await body(f"http://127.0.0.1:{port}")
    finally:
        await runner.cleanup()


def test_reset_retries_until_success():
    calls = {"n": 0}

    async def handler(_req):
        calls["n"] += 1
        return web.json_response({"success": calls["n"] >= 3})  # busy twice, then ok

    asyncio.run(_with_server(handler, lambda url: reset_prefix_cache(url, wait_s=0.01)))
    assert calls["n"] == 3


def test_reset_gives_up_when_never_successful():
    async def handler(_req):
        return web.json_response({"success": False})

    with pytest.raises(RuntimeError, match="still failing"):
        asyncio.run(_with_server(handler, lambda url: reset_prefix_cache(url, attempts=3, wait_s=0.01)))


def test_reset_explains_missing_dev_mode():
    with pytest.raises(RuntimeError, match="dev mode"):
        asyncio.run(_with_server(None, lambda url: reset_prefix_cache(url)))


def test_used_seeds_reads_run_records(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        json.dumps({"job_id": "j", "turn": 0}) + "\n"
        + json.dumps({"record": "run", "workload": "configs/smoke.json", "seed": 7}) + "\n")
    (tmp_path / "b.jsonl").write_text(
        json.dumps({"record": "run", "workload": "other.json", "seed": 9}) + "\n")
    assert used_seeds("configs/smoke.json", tmp_path) == {7}


def test_first_turn_hit_rate_only_counts_first_turns():
    from kvlease.bench.metrics import first_turn_hit_rate
    rows = [{"turn": 0, "prompt_tokens": 1000, "cached_tokens": 16},
            {"turn": 0, "prompt_tokens": 1000, "cached_tokens": 0},
            {"turn": 1, "prompt_tokens": 1500, "cached_tokens": 1400}]  # later turns ignored
    assert first_turn_hit_rate(rows) == 16 / 2000
    assert first_turn_hit_rate([{"turn": 0, "prompt_tokens": 10, "cached_tokens": None}]) is None


def test_pick_workload_sources(tmp_path):
    from kvlease.bench.run import pick_workload
    from kvlease.bench.workload import load_workload

    out = tmp_path / "res" / "agents-8.jsonl"
    cfg = {"workload": "configs/smoke.json"}

    # --agents: generated now, saved next to the results, and replayable.
    w, path, generated = pick_workload(cfg, out, agents=8, workload_seed=3, total_jobs=12)
    assert generated and path == str(tmp_path / "res" / "agents-8.workload.json")
    saved = load_workload(path)
    assert saved.agents == 8 and saved.jobs == w.jobs and len(w.jobs) == 12
    assert saved.meta["generator"]["seed"] == 3 and saved.meta["generator"]["like"] == "configs/smoke.json"

    # Same workload seed, different N: same jobs.
    w4, _, _ = pick_workload(cfg, tmp_path / "a4.jsonl", agents=4, workload_seed=3, total_jobs=12)
    assert w4.jobs == w.jobs and w4.agents == 4

    # --workload replays the saved file as-is.
    again, p2, generated2 = pick_workload(cfg, tmp_path / "x.jsonl", workload=path)
    assert not generated2 and p2 == path and again.jobs == w.jobs and again.agents == 8

    # Neither: the config's file.
    smoke, p3, _ = pick_workload(cfg, tmp_path / "y.jsonl")
    assert p3 == "configs/smoke.json" and smoke.agents is None

    with pytest.raises(ValueError, match="not both"):
        pick_workload(cfg, out, agents=8, workload=path)


def test_pause_seed_needs_agents(tmp_path):
    import pytest
    from kvlease.bench.run import pick_workload
    cfg = {"workload": "configs/smoke.json"}
    with pytest.raises(ValueError, match="only with --agents"):
        pick_workload(cfg, tmp_path / "x.jsonl", workload="configs/smoke.json", pause_seed=1)
    w, path, _ = pick_workload(cfg, tmp_path / "y.jsonl", agents=8, total_jobs=12, pause_seed=2)
    assert w.meta["generator"]["pause_seed"] == 2
    from kvlease.bench.workload import load_workload
    assert load_workload(path).jobs == w.jobs  # the redrawn pauses are what gets saved
