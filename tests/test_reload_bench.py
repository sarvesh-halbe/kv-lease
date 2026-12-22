"""Reload microbenchmark summary: per-length median and min-max, invalid reloads left out."""

from kvlease.bench.reload_bench import summarize


def row(case, t, **kw):
    return {"record": "ttft", "target_tokens": 1024, "repeat": 0, "case": case, "ttft_s": t,
            "prompt_tokens": 1000, "cached_tokens": None, **kw}


def test_summary_rates_and_invalid_reloads():
    rows = [row("cold", 0.2), row("cold", 0.4), row("gpu_hit", 0.02), row("gpu_hit", 0.04),
            row("cpu_reload", 0.05, valid=True, offload_load_bytes=2**30, offload_load_s=0.1),
            row("cpu_reload", 0.5, valid=False, offload_load_bytes=0.0, offload_load_s=0.0)]
    s = summarize(rows)[0]
    assert abs(s["cold"]["median"] - 0.3) < 1e-9
    assert s["cpu_reload"] == {"median": 0.05, "min": 0.05, "max": 0.05, "n": 1}
    assert s["cpu_reload_invalid"] == 1
    assert abs(s["reload_gib_per_s"]["median"] - 10.0) < 1e-9
    assert s["recompute_tokens_per_s"]["max"] == 5000.0
