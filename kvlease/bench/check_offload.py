"""Check that CPU offloading works, from one stock run and one offload run.

Passes if both runs finished every turn on the same jobs and pauses, KV was
copied to the CPU and back, and the hit rate (GPU + CPU) is above stock's.

    python -m kvlease.bench.check_offload results/stock.jsonl results/offload.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kvlease.bench.metrics import summarize


def workload_of(path: str) -> dict | None:
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("record") == "run":
            return {"arrival": r["arrival"], "generator": r["workload_generator"]}
    return None


def check(stock_path: str, offload_path: str) -> list[tuple[bool, str]]:
    stock, off = summarize(stock_path), summarize(offload_path)
    s, o = stock["server"], off["server"]
    stored, loaded = ((o.get(k) or 0) / 2**30 for k in ("offload_store_bytes", "offload_load_bytes"))
    w = workload_of(stock_path)
    return [
        (w is not None and w == workload_of(offload_path), "same jobs, pauses and agent count"),
        (stock["failed"] == off["failed"] == 0, f"failed jobs: stock {stock['failed']}, offload {off['failed']}"),
        (stored > 0, f"copied to the CPU: {stored:.2f} GiB"),
        (loaded > 0, f"copied back to the GPU: {loaded:.2f} GiB"),
        (o["total_hit_rate"] > s["total_hit_rate"],
         f"hit rate: stock {s['total_hit_rate']:.1%}, offload {o['total_hit_rate']:.1%}"
         f" (GPU {o['prefix_cache_hit_rate']:.1%})"),
    ]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    results = check(sys.argv[1], sys.argv[2])
    for ok, text in results:
        print("PASS" if ok else "FAIL", text)
    sys.exit(not all(ok for ok, _ in results))


if __name__ == "__main__":
    main()
