# M2 smoke run: vLLM on the lab machine

Date: 2026-12-16 (around 15:55 PST)

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| GPU | 1x NVIDIA RTX 4070 Ti, 12 GB (driver 580.178.04) |
| vLLM | 0.31.0, launched with `vllm serve Qwen/Qwen2.5-0.5B-Instruct --gpu-memory-utilization 0.5` |
| torch | 2.13.0+cu130 (CUDA runtime 13.0) |
| nvcc | 13.0.88, from `CUDA_HOME=~/kvlease-env/cuda13` |
| FlashInfer | 0.7.0.post1 |
| Python | 3.10.12 |
| Config | `configs/smoke.json` |

## Workload

- 6 sessions (agent jobs), arriving between 1.9 s and 9.7 s.
- 4 to 6 turns per session, 28 turns in total.
- First-turn input is 1041 to 1723 tokens. Each later turn adds 100 to 380 tokens of tool output.
- Output is 41 to 119 tokens per turn, forced to exact length with `ignore_eos`.
- 22 tool pauses between turns, from 0.03 s to 6.2 s (mean 1.47 s).

## Command

Run on the lab machine from `~/kv-lease` with the venv active:

```bash
python -m kvlease.bench.replay --url http://localhost:8000 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --workload configs/smoke.json --out results/smoke-vllm-2.jsonl
python -m kvlease.bench.metrics results/smoke-vllm-2.jsonl
```

## Results

All 6 jobs and 28 turns completed, with 0 errors.

| Metric | mean | p50 | p95 |
|---|---|---|---|
| Job completion time (s) | 6.48 | 6.95 | 8.87 |
| Serving time per job (s) | 1.10 | 0.96 | 1.45 |
| Time to first token (s) | 0.015 | 0.016 | 0.021 |

Throughput was 0.38 jobs/s.

Most of each job's time is tool pauses; the server accounts for about 1.1 s per job.
The server logged no waiting requests and near 0% KV cache usage, so this load does not stress it.

## Prefix cache hit rate

The vLLM log showed 75.5% and then 83.6% during this run.

Caveat: this hit rate is not from this run alone. vLLM reports it over recent requests,
and the server had also handled an earlier smoke run at 15:23 (75.1% at its end),
so the figure mixes the two runs. To get a clean number, restart the server before
the run or compare the prefix-cache counters on `/metrics` before and after.
