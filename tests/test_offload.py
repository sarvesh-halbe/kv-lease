"""CPU offloading: the server flag, the cache reset, the counters and the check."""

import asyncio
import json

from aiohttp import web

from kvlease.bench.check_offload import check
from kvlease.bench.run import reset_prefix_cache
from kvlease.bench.serve import build_command, load_run_config, server_settings
from kvlease.bench.server_metrics import diff, parse_prometheus
from test_run import _with_server

RUNS = "configs/runs/"


def test_offload_configs_differ_from_their_base_only_in_offloading():
    for base in ("llama8b-awq-1024", "llama8b-awq-1024-ttl0.5-reorder"):
        a, b = (load_run_config(f"{RUNS}{n}.json") for n in (base, f"{base}-offload20"))
        assert b.pop("kv_offloading_size") == 20
        assert b.pop("name") == f"{a.pop('name')}-offload20"
        assert a == b


def test_command_and_settings_include_the_size():
    cfg = load_run_config(f"{RUNS}llama8b-awq-1024-offload20.json")
    cmd = build_command(cfg)
    assert cmd[cmd.index("--kv-offloading-size") + 1] == "20"
    # So run.py refuses a server that was started without offloading.
    assert server_settings(cfg)["kv_offloading_size"] == 20
    stock = load_run_config(f"{RUNS}llama8b-awq-1024.json")
    assert "--kv-offloading-size" not in build_command(stock)


def test_reset_empties_the_cpu_copy_only_when_asked():
    seen = []

    async def handler(req):
        seen.append(req.query_string)
        return web.json_response({"success": True})

    asyncio.run(_with_server(handler, lambda url: reset_prefix_cache(url, cpu_too=True)))
    asyncio.run(_with_server(handler, lambda url: reset_prefix_cache(url)))
    assert seen == ["reset_external=true", ""]


def test_counters_that_appear_mid_run_count_from_zero():
    before = parse_prometheus('vllm:prefix_cache_queries_total{engine="0"} 0.0\n'
                              'vllm:external_prefix_cache_hits_total{engine="0"} 0.0\n')
    after = parse_prometheus('vllm:prefix_cache_queries_total{engine="0"} 1000.0\n'
                             'vllm:prefix_cache_hits_total{engine="0"} 50.0\n'
                             'vllm:external_prefix_cache_hits_total{engine="0"} 600.0\n'
                             'vllm:kv_offload_store_bytes_total{engine="0"} 4096.0\n'
                             'vllm:kv_offload_load_bytes_total{engine="0"} 2048.0\n')
    d = diff(before, after)
    assert d["delta"]["offload_store_bytes"] == 4096.0
    assert d["delta"]["offload_load_bytes"] == 2048.0
    assert d["prefix_cache_hit_rate"] == 0.05 and d["total_hit_rate"] == 0.65


def result_file(path, hits, cpu_hits=None, stored=None, loaded=None, pause_seed=1):
    turn = {"job_id": "j", "turn": 0, "num_turns": 1, "ready_s": 0.0, "first_token_s": 0.1, "done_s": 1.0,
            "tool_seconds": 0.0, "error": None, "prompt_tokens": 100, "cached_tokens": 0}
    server = {"record": "server_metrics", "prefix_cache_hit_rate": hits,
              "delta": {"offload_store_bytes": stored, "offload_load_bytes": loaded}}
    if cpu_hits is not None:
        server["total_hit_rate"] = hits + cpu_hits
    run = {"record": "run", "arrival": {"agents": 12}, "workload_generator": {"pause_seed": pause_seed},
           "seed": 1, "server": {}, "kv_cache": {"kv_blocks": 1024}}
    path.write_text("".join(json.dumps(r) + "\n" for r in (turn, server, run)))
    return str(path)


def test_check_passes_and_fails(tmp_path):
    stock = result_file(tmp_path / "s.jsonl", 0.08)  # a result from before offloading
    good = result_file(tmp_path / "g.jsonl", 0.05, 0.6, 2**30, 2**31)
    assert all(ok for ok, _ in check(stock, good))
    idle = result_file(tmp_path / "i.jsonl", 0.08, 0.0)  # offloading never ran
    assert [ok for ok, _ in check(stock, idle)] == [True, True, False, False, False]
    other = result_file(tmp_path / "o.jsonl", 0.05, 0.6, 2**30, 2**31, pause_seed=2)
    assert not check(stock, other)[0][0]
