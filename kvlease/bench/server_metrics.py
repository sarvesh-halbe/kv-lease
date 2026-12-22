"""Read vLLM's Prometheus /metrics before and after a run, and diff them.

vLLM's logged "Prefix cache hit rate" covers recent requests on the server,
not one run, so back-to-back runs blur together. The counters on /metrics
only ever go up, so (after - before) is exactly what this run caused, provided
nothing else sent traffic to the server meanwhile.

Fields (summed over every label set, e.g. one per engine, unless noted):
  prefix_cache_queries  counter, tokens looked up in the prefix cache
  prefix_cache_hits     counter, of those, tokens found in the cache
  preemptions           counter, requests evicted mid-run to free KV memory
  requests_waiting      gauge, requests queued right now (a snapshot, so its
                        delta only says whether the queue drained, not how
                        long it got during the run)
  kv_cache_usage        gauge, fraction of KV cache blocks in use (0..1);
                        the max over engines, since summing fractions is meaningless
  kv_pin_*              counters from our vLLM fork's --kv-pin-ttl: pins created,
                        released (expired, pressure, next turn) and reused, and
                        kv_pin_hit_tokens, the prefix-cache hit tokens that came
                        from pinned blocks (the rest of prefix_cache_hits did not),
                        and kv_pin_skipped_cost, turns --kv-pin-policy adaptive left
                        unpinned because the waiting a pin would cause outweighed it.
  kv_pin_chosen_ttl     histogram of the T --kv-pin-policy adaptive gave each pin:
                        count, sum and per-bin counts (each bin is (previous le, le]),
                        diffed like the counters. None when the server has none.
  kv_reorder_*          counters from --kv-reorder: requests admitted ahead of an
                        earlier-arriving one (moved), and requests moved ahead of
                        pinned ones by --kv-reorder-max-wait (aged).
  kv_queue_wait_max_s   gauge, the longest queue wait since the last prefix cache
                        reset, counting requests still waiting; recorded as its
                        value after the run. Fork only, with a pin TTL or reorder.
                        Stock vLLM has none of the fork metrics: None there.
  cpu_hits              counter, tokens found in the CPU copy of the cache after
                        missing on the GPU. prefix_cache_hits is GPU only, so with
                        CPU offloading the real hit rate is total_hit_rate.
  offload_*             counters, bytes and seconds of KV copied to the CPU (store)
                        and back (load). None unless --kv-offloading-size is on.

With several servers (client-side routing), combine() adds their counters up
the same way it is done for engines: sums, except the two max fields.

The two gauges only mean something while the run is going, so sample()
polls them about once a second and summarize_samples() keeps peak and mean.
"""

from __future__ import annotations

import asyncio
import re
import time

import aiohttp

METRICS = {
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
    "requests_waiting": "vllm:num_requests_waiting",
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "kv_pin_created": "vllm:kv_pin_created_total",
    "kv_pin_released_expired": "vllm:kv_pin_released_expired_total",
    "kv_pin_released_pressure": "vllm:kv_pin_released_pressure_total",
    "kv_pin_released_next_turn": "vllm:kv_pin_released_next_turn_total",
    "kv_pin_reused": "vllm:kv_pin_reused_total",
    "kv_pin_hit_tokens": "vllm:kv_pin_hit_tokens_total",
    "kv_pin_skipped_cost": "vllm:kv_pin_skipped_cost_total",
    "kv_reorder_moved": "vllm:kv_reorder_moved_total",
    "kv_reorder_aged": "vllm:kv_reorder_aged_total",
    "kv_queue_wait_max_s": "vllm:kv_queue_wait_max_seconds",
    "cpu_hits": "vllm:external_prefix_cache_hits_total",
    "offload_store_bytes": "vllm:kv_offload_store_bytes_total",
    "offload_load_bytes": "vllm:kv_offload_load_bytes_total",
    "offload_store_s": "vllm:kv_offload_store_time_total",
    "offload_load_s": "vllm:kv_offload_load_time_total",
}
# How to combine label sets (one per engine). Everything else is summed.
_USE_MAX = {"kv_cache_usage", "kv_queue_wait_max_s"}
# Only these get a before/after delta; the gauges are covered by sampling.
_DIFFED = ("prefix_cache_queries", "prefix_cache_hits", "preemptions", "requests_waiting")
# Fork-only counters: diffed when the server exports them, None otherwise.
PIN = ("kv_pin_created", "kv_pin_released_expired", "kv_pin_released_pressure",
       "kv_pin_released_next_turn", "kv_pin_reused", "kv_pin_hit_tokens",
       "kv_pin_skipped_cost", "kv_reorder_moved", "kv_reorder_aged")
# Histogram from --kv-pin-policy adaptive, kept as kv_pin_chosen_ttl:{bucket le|count|sum}.
CHOSEN_TTL = "vllm:kv_pin_chosen_ttl_seconds"
_LE = re.compile(r'le="([^"]+)"')
# vLLM exports these only after the first copy, so a missing "before" is zero.
OFFLOAD = ("offload_store_bytes", "offload_load_bytes", "offload_store_s", "offload_load_s")
SAMPLED = ("requests_waiting", "kv_cache_usage")


def parse_prometheus(text: str) -> dict[str, float]:
    """Pick our metrics out of Prometheus text format, combining label sets."""
    wanted = {v: k for k, v in METRICS.items()}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0]
        if name.startswith(CHOSEN_TTL):
            part = name[len(CHOSEN_TTL):]
            le = _LE.search(name_part) if part == "_bucket" else None
            key = {"_count": "kv_pin_chosen_ttl:count", "_sum": "kv_pin_chosen_ttl:sum"}.get(part)
            if le:
                key = f"kv_pin_chosen_ttl:{le.group(1)}"
            if key:
                out[key] = out.get(key, 0.0) + float(value)
        elif name in wanted:
            key, v = wanted[name], float(value)
            if key not in out:
                out[key] = v
            else:
                out[key] = max(out[key], v) if key in _USE_MAX else out[key] + v
    return out


def combine(servers: list[dict[str, float]]) -> dict[str, float]:
    """One set of metrics for several servers: sums, except the _USE_MAX fields."""
    out: dict[str, float] = {}
    for m in servers:
        for k, v in m.items():
            if k not in out:
                out[k] = v
            else:
                out[k] = max(out[k], v) if k in _USE_MAX else out[k] + v
    return out


async def scrape(session: aiohttp.ClientSession, url: str) -> dict[str, float] | None:
    """Return our metrics from {url}/metrics, or None if the server has none (e.g. the fake server)."""
    try:
        # Own short timeout, so a stuck scrape can't hold up the run or the sampler.
        async with session.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status != 200:
                return None
            parsed = parse_prometheus(await resp.text())
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return None
    return parsed or None


def diff(before: dict[str, float] | None, after: dict[str, float] | None) -> dict | None:
    """Build the per-run record. None if either scrape failed."""
    if before is None or after is None:
        return None
    delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in _DIFFED}
    for k in PIN:
        delta[k] = after[k] - before[k] if k in before and k in after else None
    # Not a delta: the fork resets it with the prefix cache, which run.py does before each run.
    delta["kv_queue_wait_max_s"] = after.get("kv_queue_wait_max_s")
    delta["kv_pin_chosen_ttl"] = chosen_ttl_delta(before, after)
    for k in OFFLOAD:
        delta[k] = after[k] - before.get(k, 0.0) if k in after else None
    delta["cpu_hits"] = after.get("cpu_hits", 0.0) - before.get("cpu_hits", 0.0)
    q, h = delta["prefix_cache_queries"], delta["prefix_cache_hits"]
    return {
        "before": before,
        "after": after,
        "delta": delta,
        "prefix_cache_hit_rate": h / q if q > 0 else None,
        "total_hit_rate": (h + delta["cpu_hits"]) / q if q > 0 else None,  # GPU + CPU
    }


def chosen_ttl_delta(before: dict[str, float], after: dict[str, float]) -> dict | None:
    """This run's chosen-T histogram: count, sum, and how many pins fell in each
    bin (previous le, le]. None if the server exports no such histogram."""
    if "kv_pin_chosen_ttl:count" not in after or "kv_pin_chosen_ttl:count" not in before:
        return None
    d = {k.split(":", 1)[1]: after[k] - before.get(k, 0.0) for k in after if k.startswith("kv_pin_chosen_ttl:")}
    les = sorted((k for k in d if k not in ("count", "sum")), key=float)
    cum = [d[le] for le in les]
    bins = {le: c - (cum[i - 1] if i else 0.0) for i, (le, c) in enumerate(zip(les, cum))}
    return {"count": d["count"], "sum": d["sum"], "bins": bins}


async def sample(
    session: aiohttp.ClientSession, url: str, interval_s: float, stop: asyncio.Event, t0: float,
) -> list[dict]:
    """Poll one server's gauges every interval_s until stop is set. Failed scrapes are skipped."""
    return (await sample_servers(session, [url], interval_s, stop, t0))[0]


async def sample_servers(
    session: aiohttp.ClientSession, urls: list[str], interval_s: float, stop: asyncio.Event, t0: float,
) -> list[list[dict]]:
    """Poll all servers together, one list of samples per server. The lists line up:
    if any scrape fails, that poll is skipped for every server."""
    samples: list[list[dict]] = [[] for _ in urls]
    while not stop.is_set():
        got = await asyncio.gather(*(scrape(session, u) for u in urls))
        if all(m is not None for m in got):
            t = round(time.monotonic() - t0, 3)
            for xs, m in zip(samples, got):
                xs.append({"t_s": t, **{k: m.get(k) for k in SAMPLED}})
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_s)
        except asyncio.TimeoutError:
            pass
    return samples


def combine_samples(per_server: list[list[dict]]) -> list[dict]:
    """Merge lined-up samples: waiting requests add up, KV usage is the fullest server's."""
    return [{"t_s": polls[0]["t_s"], **dict.fromkeys(SAMPLED),
             **combine([{k: p[k] for k in SAMPLED if p.get(k) is not None} for p in polls])}
            for polls in zip(*per_server)]


def summarize_samples(samples: list[dict], interval_s: float) -> dict | None:
    """Peak and mean of each gauge over the run. None if nothing was sampled."""
    if not samples:
        return None
    out: dict = {"samples": len(samples), "interval_s": interval_s}
    for k in SAMPLED:
        xs = [s[k] for s in samples if s.get(k) is not None]
        out[k] = {"peak": max(xs), "mean": sum(xs) / len(xs)} if xs else None
    return out
