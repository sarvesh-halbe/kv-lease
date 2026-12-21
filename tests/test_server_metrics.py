"""The /metrics diff: parsing, summing across engines, and the per-run hit rate."""

import asyncio
import socket
import time

import aiohttp
from aiohttp import web

from kvlease.bench.server_metrics import OFFLOAD, PIN, diff, parse_prometheus, sample, summarize_samples


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

SAMPLE = """\
# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:prefix_cache_queries_total{engine="1",model_name="m"} 500.0
vllm:prefix_cache_queries_created{engine="0",model_name="m"} 1.79e+09
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 600.0
vllm:num_preemptions_total{engine="0",model_name="m"} 2.0
vllm:num_requests_waiting{engine="0",model_name="m"} 3.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="m",reason="capacity"} 3.0
"""


def test_parse_sums_engines_and_skips_lookalikes():
    m = parse_prometheus(SAMPLE)
    assert m == {"prefix_cache_queries": 1500.0, "prefix_cache_hits": 600.0,
                 "preemptions": 2.0, "requests_waiting": 3.0}


def test_diff_gives_per_run_hit_rate():
    before = {"prefix_cache_queries": 1500.0, "prefix_cache_hits": 600.0,
              "preemptions": 2.0, "requests_waiting": 3.0}
    after = {"prefix_cache_queries": 2500.0, "prefix_cache_hits": 1400.0,
             "preemptions": 2.0, "requests_waiting": 0.0}
    d = diff(before, after)
    assert d["delta"] == {"prefix_cache_queries": 1000.0, "prefix_cache_hits": 800.0,
                          "preemptions": 0.0, "requests_waiting": -3.0,
                          **dict.fromkeys(PIN + OFFLOAD), "cpu_hits": 0.0, "kv_queue_wait_max_s": None,
                          "kv_pin_chosen_ttl": None}  # stock vLLM: no pin counters
    assert d["prefix_cache_hit_rate"] == 0.8  # not the lifetime 1400/2500


def test_diff_handles_missing_scrape_and_no_traffic():
    assert diff(None, {"prefix_cache_queries": 1.0}) is None
    assert diff({}, {})["prefix_cache_hit_rate"] is None


def test_kv_usage_takes_max_over_engines():
    text = ('vllm:kv_cache_usage_perc{engine="0"} 0.25\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.75\n')
    assert parse_prometheus(text) == {"kv_cache_usage": 0.75}


def test_summarize_samples_peak_and_mean():
    samples = [{"t_s": 0.0, "requests_waiting": 0.0, "kv_cache_usage": 0.1},
               {"t_s": 1.0, "requests_waiting": 4.0, "kv_cache_usage": 0.5},
               {"t_s": 2.0, "requests_waiting": 2.0, "kv_cache_usage": None}]
    s = summarize_samples(samples, 1.0)
    assert s["samples"] == 3
    assert s["requests_waiting"] == {"peak": 4.0, "mean": 2.0}
    assert s["kv_cache_usage"] == {"peak": 0.5, "mean": 0.3}  # None sample skipped
    assert summarize_samples([], 1.0) is None


def test_sampler_polls_during_run():
    # A stub /metrics whose queue grows on every scrape; poll at 50 ms for ~0.3 s.
    async def go():
        calls = {"n": 0}

        async def metrics(_req):
            calls["n"] += 1
            return web.Response(text=f'vllm:num_requests_waiting{{engine="0"}} {calls["n"]}\n'
                                     'vllm:kv_cache_usage_perc{engine="0"} 0.5\n')

        app = web.Application()
        app.router.add_get("/metrics", metrics)
        runner = web.AppRunner(app)
        await runner.setup()
        port = _free_port()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            stop = asyncio.Event()
            async with aiohttp.ClientSession() as session:
                task = asyncio.create_task(
                    sample(session, f"http://127.0.0.1:{port}", 0.05, stop, time.monotonic()))
                await asyncio.sleep(0.3)
                stop.set()
                return await task
        finally:
            await runner.cleanup()

    samples = asyncio.run(go())
    assert 3 <= len(samples) <= 8
    assert [s["requests_waiting"] for s in samples] == list(range(1, len(samples) + 1))
    assert all(s["kv_cache_usage"] == 0.5 for s in samples)


def test_pin_counters_parsed_and_diffed():
    text = ('vllm:kv_pin_created_total{engine="0",model_name="m"} 7.0\n'
            'vllm:kv_pin_created_created{engine="0",model_name="m"} 1.79e+09\n'
            'vllm:kv_pin_reused_total{engine="0",model_name="m"} 5.0\n'
            'vllm:kv_pin_released_expired_total{engine="0",model_name="m"} 1.0\n'
            'vllm:kv_pin_released_pressure_total{engine="0",model_name="m"} 0.0\n'
            'vllm:kv_pin_released_next_turn_total{engine="0",model_name="m"} 4.0\n'
            'vllm:kv_pin_hit_tokens_total{engine="0",model_name="m"} 960.0\n')
    after = parse_prometheus(text)
    assert after["kv_pin_created"] == 7.0 and after["kv_pin_released_pressure"] == 0.0
    before = {k: 0.0 for k in PIN}
    d = diff(before, after)["delta"]
    assert (d["kv_pin_created"], d["kv_pin_reused"], d["kv_pin_released_next_turn"]) == (7.0, 5.0, 4.0)
    assert d["kv_pin_hit_tokens"] == 960.0
    # A fork built before kv_pin_hit_tokens existed: that one delta is None.
    old = {k: v for k, v in after.items() if k != "kv_pin_hit_tokens"}
    assert diff(before, old)["delta"]["kv_pin_hit_tokens"] is None


def test_reorder_counters_and_longest_wait():
    before = parse_prometheus('vllm:kv_reorder_moved_total{engine="0",model_name="m"} 3.0\n'
                              'vllm:kv_reorder_aged_total{engine="0",model_name="m"} 0.0\n'
                              'vllm:kv_queue_wait_max_seconds{engine="0",model_name="m"} 0.0\n')
    after = parse_prometheus('vllm:kv_reorder_moved_total{engine="0",model_name="m"} 10.0\n'
                             'vllm:kv_reorder_aged_total{engine="0",model_name="m"} 2.0\n'
                             'vllm:kv_queue_wait_max_seconds{engine="0",model_name="m"} 4.5\n'
                             'vllm:kv_queue_wait_max_seconds{engine="1",model_name="m"} 7.25\n')
    d = diff(before, after)["delta"]
    assert (d["kv_reorder_moved"], d["kv_reorder_aged"]) == (7.0, 2.0)
    assert d["kv_queue_wait_max_s"] == 7.25  # the value after the run, max over engines
    stock = diff({}, {"prefix_cache_queries": 1.0})["delta"]
    assert stock["kv_reorder_moved"] is None and stock["kv_queue_wait_max_s"] is None


def _ttl_histogram(counts, total, ttl_sum):
    """Prometheus text for the chosen-T histogram, cumulative like the real one."""
    lines, cum = [], 0.0
    for le, n in counts:
        cum += n
        lines.append(f'vllm:kv_pin_chosen_ttl_seconds_bucket{{engine="0",le="{le}",model_name="m"}} {cum}')
    lines.append(f'vllm:kv_pin_chosen_ttl_seconds_count{{engine="0",model_name="m"}} {total}')
    lines.append(f'vllm:kv_pin_chosen_ttl_seconds_sum{{engine="0",model_name="m"}} {ttl_sum}')
    lines.append('vllm:kv_pin_chosen_ttl_seconds_created{engine="0",model_name="m"} 1.79e+09')
    return "\n".join(lines) + "\n"


def test_adaptive_skipped_and_chosen_ttl_histogram():
    before = parse_prometheus(_ttl_histogram([("2.0", 1), ("4.0", 2), ("+Inf", 0)], 3, 9.0)
                              + 'vllm:kv_pin_skipped_cost_total{engine="0",model_name="m"} 4.0\n')
    after = parse_prometheus(_ttl_histogram([("2.0", 3), ("4.0", 7), ("+Inf", 0)], 10, 31.5)
                             + 'vllm:kv_pin_skipped_cost_total{engine="0",model_name="m"} 9.0\n')
    d = diff(before, after)["delta"]
    assert d["kv_pin_skipped_cost"] == 5.0
    # Per-bin counts for this run only: 2 pins at <= 2 s, 5 in (2, 4].
    assert d["kv_pin_chosen_ttl"] == {"count": 7.0, "sum": 22.5,
                                      "bins": {"2.0": 2.0, "4.0": 5.0, "+Inf": 0.0}}
    # Fixed-policy or stock servers: no histogram, no skipped counter.
    plain = diff({"prefix_cache_queries": 0.0}, {"prefix_cache_queries": 1.0})["delta"]
    assert plain["kv_pin_chosen_ttl"] is None and plain["kv_pin_skipped_cost"] is None
