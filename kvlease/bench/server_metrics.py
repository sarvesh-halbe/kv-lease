"""Read vLLM's Prometheus /metrics before and after a run, and diff them.

vLLM's logged "Prefix cache hit rate" covers recent requests on the server,
not one run, so back-to-back runs blur together. The counters on /metrics
only ever go up, so (after - before) is exactly what this run caused, provided
nothing else sent traffic to the server meanwhile.

Fields (summed over every label set, e.g. one per engine):
  prefix_cache_queries  counter, tokens looked up in the prefix cache
  prefix_cache_hits     counter, of those, tokens found in the cache
  preemptions           counter, requests evicted mid-run to free KV memory
  requests_waiting      gauge, requests queued right now (a snapshot, so its
                        delta only says whether the queue drained, not how
                        long it got during the run)
"""

from __future__ import annotations

import aiohttp

METRICS = {
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
    "requests_waiting": "vllm:num_requests_waiting",
}


def parse_prometheus(text: str) -> dict[str, float]:
    """Pick our metrics out of Prometheus text format, summing across labels."""
    wanted = {v: k for k, v in METRICS.items()}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0]
        if name in wanted:
            out[wanted[name]] = out.get(wanted[name], 0.0) + float(value)
    return out


async def scrape(session: aiohttp.ClientSession, url: str) -> dict[str, float] | None:
    """Return our metrics from {url}/metrics, or None if the server has none (e.g. the fake server)."""
    try:
        async with session.get(f"{url}/metrics") as resp:
            if resp.status != 200:
                return None
            parsed = parse_prometheus(await resp.text())
    except aiohttp.ClientError:
        return None
    return parsed or None


def diff(before: dict[str, float] | None, after: dict[str, float] | None) -> dict | None:
    """Build the per-run record. None if either scrape failed."""
    if before is None or after is None:
        return None
    delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in METRICS}
    q, h = delta["prefix_cache_queries"], delta["prefix_cache_hits"]
    return {
        "before": before,
        "after": after,
        "delta": delta,
        "prefix_cache_hit_rate": h / q if q > 0 else None,
    }
