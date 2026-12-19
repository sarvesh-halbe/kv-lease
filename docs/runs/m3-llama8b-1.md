# M3 run: smoke workload on Llama 3.1 8B AWQ

Date: 2026-12-18

First run on the 8B model. Same harness as smoke run 4: server started by `serve.py` in dev mode,
prefix cache reset just before the run, fresh seed, prefix-cache numbers from `/metrics` differences.

## Setup

| | |
|---|---|
| Model | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (4-bit AWQ weights, Marlin kernels) |
| GPU | 1x NVIDIA RTX 4070 Ti, 12 GB (driver 580.178.04) |
| vLLM | 0.31.0 |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192` |
| Server env | `VLLM_SERVER_DEV_MODE=1` |
| torch / nvcc / FlashInfer / Python | 2.13.0+cu130 / 13.0.88 / 0.7.0.post1 / 3.10.12 |
| Run config | `configs/runs/smoke-llama8b-awq.json` (`gpu_memory_utilization` 0.85, `num_gpu_blocks` unset, `max_model_len` 8192) |
| Weights | 5.39 GiB |
| KV cache | 2.79 GiB available, 22,848 tokens from the startup log, block size 16, so 1,428 blocks (vLLM reports the same) |
| KV size per token | 128 KiB: 2 (K, V) × 32 layers × 8 KV heads × 128 head size × 2 bytes (fp16); the log gives 2.79 GiB / 22,848 ≈ the same |
| Code | branch `server-metrics-diff` at `d7b94bf` |

## Workload

The same trace as smoke run 4, `configs/smoke.json`: 6 sessions with 4 to 6 turns each (28 turns),
arriving between 1.9 s and 9.7 s, with 22 tool pauses of 0.03 to 6.2 s. Seed 1472362769.

## Command

Run on the lab machine from `~/kv-lease` with the venv active:

```bash
python -m kvlease.bench.serve configs/runs/smoke-llama8b-awq.json
python -m kvlease.bench.run configs/runs/smoke-llama8b-awq.json --out results/smoke-llama8b-1.jsonl
python -m kvlease.bench.metrics results/smoke-llama8b-1.jsonl
```

## Results

All 6 jobs and 28 turns completed, with 0 errors.

### Peak tokens per session (final prompt + output)

| Job | Turns | Peak tokens | Same job on 0.5B |
|---|---|---|---|
| job-0000 | 6 | 2,839 (2,741 + 98) | 2,829 |
| job-0001 | 4 | 2,476 (2,376 + 100) | 2,462 |
| job-0002 | 5 | 2,218 (2,164 + 54) | 2,206 |
| job-0003 | 4 | 2,501 (2,458 + 43) | 2,487 |
| job-0004 | 5 | 3,404 (3,301 + 103) | 3,392 |
| job-0005 | 4 | 2,132 (2,013 + 119) | 2,118 |
| Total | | 15,570 (68% of 22,848; mean 2,595) | |

Llama's tokenizer gives 10 to 14 more tokens per session than Qwen's for the same text.

### Cache and queue

| | 8B run 1 | Smoke run 4 (0.5B) |
|---|---|---|
| First-turn prefix hit rate | 2.0% | 1.0% |
| Per-run prefix hit rate | 75.3% (40,928 of 54,377 tokens) | 75.1% |
| Preemptions | 0 | 0 |
| Waiting requests, peak / mean | 0 / 0.00 (22 samples) | 0 / 0.00 |
| KV cache usage, peak / mean | 43.7% / 14.2% | 0.7% / 0.2% |

### Timing

| | 8B run 1 | Smoke run 4 | Change |
|---|---|---|---|
| Job completion time mean / p50 / p95 (s) | 11.14 / 11.58 / 14.71 | 6.51 / 6.98 / 8.93 | +71% / +66% / +65% |
| Serving time per job, mean (s) | 5.76 | 1.13 | +411% |
| TTFT mean / p95 (ms) | 141 / 346 | 19.8 / 29.5 | ×7 / ×12 |
| TTFT first turns / later turns (ms) | 291 / 100 | 28.5 / 17.4 | |
| Throughput (jobs/s) | 0.301 | 0.379 | −21% |

Per job, completion time rose 40% to 140%; tool time is identical, so all of it is server time.

## Findings

1. **The cache is used, but there is still no pressure.** Peak KV usage was 43.7%, with no waiting requests
   and no preemptions. The hit rate (75.3%) matches the 0.5B baseline (75.1%), as expected when nothing is evicted.
2. **First-turn hits doubled to 2.0%, which is still clean.** Llama's chat template adds a fixed header before the
   system prompt, so every session after the first shares two 16-token blocks instead of one.
3. **Peak KV usage (43.7%) is below the sum of session peaks (68%).** Sessions do not peak at the same time,
   the gauge counts only blocks held by running requests (not cached blocks idle between turns), and
   1-second sampling can miss short spikes.
4. **The 8B model is slower mostly in decode.** Serving time per job rose from 1.1 s to 5.8 s; first-turn TTFT
   rose to 291 ms for 1,000 to 1,800-token prefills.
