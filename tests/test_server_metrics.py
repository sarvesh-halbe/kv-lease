"""The /metrics diff: parsing, summing across engines, and the per-run hit rate."""

from kvlease.bench.server_metrics import diff, parse_prometheus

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
                          "preemptions": 0.0, "requests_waiting": -3.0}
    assert d["prefix_cache_hit_rate"] == 0.8  # not the lifetime 1400/2500


def test_diff_handles_missing_scrape_and_no_traffic():
    assert diff(None, {"prefix_cache_queries": 1.0}) is None
    assert diff({}, {})["prefix_cache_hit_rate"] is None
