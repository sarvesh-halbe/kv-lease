# kv-lease

TTL-based KV-cache pinning for LLM agents on vLLM (reproducing [Continuum](https://arxiv.org/abs/2511.02230)), and lease-aware routing across GPUs.

**Status: early work in progress. There are no performance results yet.**

## Why

LLM agents call the model, run a tool, then call the model again with a longer
context. Stock vLLM frees a finished request's KV cache when others are
waiting, so a returning agent pays for recomputation and queues again.
Continuum (Li et al., 2025) pins the KV cache on the GPU for a time-to-live
(TTL) after a tool call. This repo:

1. reproduces that idea independently on Llama-3.1-8B in a vLLM fork (planned),
2. benchmarks where agent latency goes (in progress: traffic generator),
3. tests a router that weighs where an agent's pinned cache lives, and how much
   TTL it has left, against queueing and recomputation cost (planned).

Credit: Continuum's design and the authors' preview code
([Hanchenli/vllm-continuum](https://github.com/Hanchenli/vllm-continuum)) are
theirs. This repo is a separate implementation, and claims here are limited to
what its own measurements show.

## Layout

```
kvlease/bench/workload.py     agent jobs and turns: load from JSON or generate synthetic ones
kvlease/bench/replay.py       replays jobs against any OpenAI-compatible server (vLLM, router, fake)
kvlease/bench/fake_server.py  fake server for testing without a GPU (not a performance model)
kvlease/bench/metrics.py      job completion time, serving time, TTFT, throughput
tests/                        end-to-end tests against the fake server
```

## Quick start (no GPU)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

# terminal 1: fake server, at most 4 requests at once
python -m kvlease.bench.fake_server --port 8000 --max-concurrent 4
# terminal 2: 10 synthetic agents, then the summary
python -m kvlease.bench.replay --url http://localhost:8000 --synthetic-jobs 10 --out results/fake.jsonl
python -m kvlease.bench.metrics results/fake.jsonl
```

Against vLLM, point `--url` at the server and set `--model` to the served model name.
