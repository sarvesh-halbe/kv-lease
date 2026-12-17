# M3 smoke run 4: clean-cache baseline on the lab machine

Date: 2026-12-17 (around 12:05 PST)

First run with the new harness. The server was relaunched in dev mode, the
prefix cache was reset just before the run, and the generator used a fresh seed.
Prefix-cache numbers come from `/metrics` counter differences, so they cover this run only.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| GPU | 1x NVIDIA RTX 4070 Ti, 12 GB (driver 580.178.04) |
| vLLM | 0.31.0 |
| Server command | `vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --gpu-memory-utilization 0.5 --enable-prompt-tokens-details` |
| Server env | `VLLM_SERVER_DEV_MODE=1` |
| torch | 2.13.0+cu130 (CUDA runtime 13.0) |
| nvcc | 13.0.88, from `CUDA_HOME=~/kvlease-env/cuda13` |
| FlashInfer | 0.7.0.post1 |
| Python | 3.10.12 |
| Run config | `configs/runs/smoke-0.5b.json` (`gpu_memory_utilization` 0.5, `num_gpu_blocks` unset) |
| KV cache | 367,248 tokens from the startup log, block size 16, so 22,953 blocks (vLLM reports the same) |
| Code | branch `server-metrics-diff` at `11081fb` |

## Workload

The same trace as M2, `configs/smoke.json`: 6 sessions with 4 to 6 turns each (28 turns),
arriving between 1.9 s and 9.7 s, and 22 tool pauses of 0.03 to 6.2 s (mean 1.47 s).
Seed 333501409 (M2 used seed 0), so the filler text differs from every earlier run.

## Command

Run on the lab machine from `~/kv-lease` with the venv active:

```bash
python -m kvlease.bench.serve configs/runs/smoke-0.5b.json
python -m kvlease.bench.run configs/runs/smoke-0.5b.json --out results/smoke-vllm-4.jsonl
python -m kvlease.bench.metrics results/smoke-vllm-4.jsonl
```

## Results

All 6 jobs and 28 turns completed, with 0 errors.

| Metric | Run 4 | M2 | Change |
|---|---|---|---|
| First-turn prefix hit rate | 1.0% | not measured | |
| Per-run prefix hit rate | 75.1% (40,496 of 53,923 tokens) | 83.6% (logged, mixes two runs) | −10% |
| Preemptions | 0 | not measured | |
| Waiting requests, peak / mean | 0 / 0.00 (18 samples, 1 s apart) | 0 in the log | |
| KV cache usage, peak / mean | 0.7% / 0.2% | | |
| KV blocks | 22,953 | 22,001 | +4.3% |
| Job completion time mean / p50 / p95 (s) | 6.51 / 6.98 / 8.93 | 6.48 / 6.95 / 8.87 | under +1% |
| Serving time per job mean / p95 (s) | 1.13 / 1.50 | 1.10 / 1.45 | +3% / +4% |
| Time to first token mean / p50 / p95 (ms) | 19.8 / 17.7 / 29.5 | 15.4 / 15.6 / 20.9 | +28% / +14% / +41% |
| First-turn TTFT mean (ms) | 28.5 | 13.9 | +105% |
| Later-turn TTFT mean (ms) | 17.4 | 15.8 | +10% |
| Throughput (jobs/s) | 0.379 | 0.379 | 0% |

## Findings

1. **M2's hit rate and TTFT were inflated by a warm cache.** M2 used the same seed as the run before it,
   so every prompt, first turns included, was already cached. The 83.6% hit rate and the 13.9 ms
   first-turn TTFT were both too good. An earlier run on the same harness without a reset (run 3)
   showed 96.0% for the same reason.
2. **The clean baseline is 75.1% per-run hit rate and 28.5 ms first-turn TTFT.** With a reset cache
   and a fresh seed, first turns hit only 1.0% (one shared 16-token block of chat template and
   system prompt), so nearly all the 75.1% is reuse between turns within a job. First turns now pay a full
   prefill of 1,000 to 1,700 tokens. Later-turn TTFT rose 1.6 ms; with 22 turns that may be noise.
3. **KV blocks rose 4.3% at the same setting.** `gpu_memory_utilization` was 0.5 in both runs, but the
   server got 22,953 blocks instead of 22,001, likely from slightly more free GPU memory at startup.
   Cache capacity is not fixed by the setting alone, so block counts must be recorded per run
   (and pinned with `num_gpu_blocks` when runs must be compared under memory pressure).

The smoke workload never queues and uses under 1% of the KV cache, so it tests the harness, not eviction.
