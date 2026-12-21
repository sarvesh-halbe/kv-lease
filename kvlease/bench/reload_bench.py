"""Reload microbenchmark: TTFT of one long prompt from the GPU cache, from the CPU copy, and cold.

Needs a server with CPU offloading (--kv-offloading-size) and VLLM_SERVER_DEV_MODE=1, e.g.
started by serve.py from configs/runs/llama8b-awq-1024-ml16k-offload20.json. For each target
length and repeat:

  1. reset the GPU prefix cache and the CPU copy;
  2. cold: send a fresh prompt of that length (no cached tokens);
  3. GPU hit: send the same prompt again at once;
  4. push it out of the GPU: send unrelated filler prompts, --filler-tokens in all (more than the
     GPU cache holds), one after another;
  5. CPU reload: send the prompt a third time. The offload load counter
     (vllm:kv_offload_load_bytes_total) must move, or the measurement is marked invalid.

Every request is one chat message, max_tokens 1, streamed; TTFT is request sent to first token,
client side. Prompt lengths are calibrated with the server's /tokenize. Each measurement is one
line of --out; the summary per length gives median and min–max TTFT per case, the reload rate
(load bytes / load seconds from /metrics, for the reload request) and the recompute rate (prompt
tokens / cold TTFT).

Usage (repo root):
    python -m kvlease.bench.reload_bench --lengths 1024 4096 15360 --repeats 5 \\
        --out results/reload-bench.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp

from kvlease.bench import server_metrics
from kvlease.bench.replay import filler_text
from kvlease.bench.run import reset_prefix_cache


async def n_tokens(session: aiohttp.ClientSession, url: str, model: str, text: str) -> int:
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    async with session.post(f"{url}/tokenize", json=body) as resp:
        resp.raise_for_status()
        return (await resp.json())["count"]


async def text_of_length(session, url, model, target: int, tag: str, rng: random.Random) -> tuple[str, int]:
    """Filler text whose chat prompt is within 0.5% of target tokens (a few tries)."""
    words = target
    for _ in range(6):
        text = filler_text(words, random.Random(rng.random()), tag)
        n = await n_tokens(session, url, model, text)
        if abs(n - target) <= max(4, target * 0.005):
            return text, n
        words = max(8, round(words * target / n))
    return text, n


async def ttft(session, url, model, text: str) -> tuple[float, dict]:
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 1,
            "min_tokens": 1, "ignore_eos": True, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.monotonic()
    first, usage = None, None
    async with session.post(f"{url}/v1/chat/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if first is None and any(c.get("delta", {}).get("content") for c in chunk.get("choices", [])):
                first = time.monotonic()
    if first is None:
        raise RuntimeError("no token streamed")
    return first - t0, usage or {}


def cached(usage: dict) -> int | None:
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


async def one(session, url, model, target: int, rep: int, filler_tokens: int, rng) -> list[dict]:
    await reset_prefix_cache(url, cpu_too=True)
    text, n = await text_of_length(session, url, model, target, f"bench L{target} r{rep}", rng)
    out = []

    def rec(case, t, usage, **kw):
        out.append({"record": "ttft", "target_tokens": target, "repeat": rep, "case": case, "ttft_s": t,
                    "prompt_tokens": usage.get("prompt_tokens", n), "cached_tokens": cached(usage), **kw})

    t, u = await ttft(session, url, model, text)
    rec("cold", t, u)
    t, u = await ttft(session, url, model, text)
    rec("gpu_hit", t, u)
    sent, k = 0, 0
    while sent < filler_tokens:  # unrelated prompts, until the GPU cache has turned over
        ftext, fn = await text_of_length(session, url, model, min(7000, filler_tokens - sent + 64),
                                         f"filler L{target} r{rep} {k}", rng)
        await ttft(session, url, model, ftext)
        sent, k = sent + fn, k + 1
    before = await server_metrics.scrape(session, url)
    t, u = await ttft(session, url, model, text)
    after = await server_metrics.scrape(session, url)
    d = {key: after.get(key, 0.0) - before.get(key, 0.0)
         for key in ("offload_load_bytes", "offload_load_s", "cpu_hits", "prefix_cache_hits", "prefix_cache_queries")}
    rec("cpu_reload", t, u, filler_tokens=sent, valid=d["offload_load_bytes"] > 0, **d)
    return out


def summarize(rows: list[dict]) -> list[dict]:
    def mm(xs):
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)} if xs else None
    out = []
    for target in sorted({r["target_tokens"] for r in rows}):
        rs = [r for r in rows if r["target_tokens"] == target]
        cpu = [r for r in rs if r["case"] == "cpu_reload" and r["valid"]]
        cold = [r for r in rs if r["case"] == "cold"]
        out.append({
            "target_tokens": target,
            "prompt_tokens": mm([r["prompt_tokens"] for r in cold]),
            **{case: mm([r["ttft_s"] for r in rs if r["case"] == case and r.get("valid", True)])
               for case in ("gpu_hit", "cpu_reload", "cold")},
            "cpu_reload_invalid": sum(1 for r in rs if r["case"] == "cpu_reload" and not r["valid"]),
            "reload_gib_per_s": mm([r["offload_load_bytes"] / r["offload_load_s"] / 2**30
                                    for r in cpu if r["offload_load_s"] > 0]),
            "reload_gib": mm([r["offload_load_bytes"] / 2**30 for r in cpu]),
            "recompute_tokens_per_s": mm([r["prompt_tokens"] / r["ttft_s"] for r in cold]),
        })
    return out


async def main_async(a) -> None:
    rng = random.Random(a.seed)
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        for target in a.lengths:
            for rep in range(a.repeats):
                got = await one(session, a.url, a.model, target, rep, a.filler_tokens, rng)
                rows += got
                print(" ".join(f"{r['case']} {r['ttft_s'] * 1000:.0f} ms" for r in got),
                      f"(L {target}, repeat {rep + 1}, prompt {got[0]['prompt_tokens']} tokens,"
                      f" reload {got[-1]['offload_load_bytes'] / 2**30:.3f} GiB, valid {got[-1]['valid']})", flush=True)
    summary = summarize(rows)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows + [{"record": "summary", "lengths": summary, "seed": a.seed, "url": a.url,
                          "model": a.model, "filler_tokens": a.filler_tokens}]:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 15360])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--filler-tokens", type=int, default=28000,
                   help="unrelated prompt tokens sent between the GPU hit and the reload")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
