# TTL pin sweep 1: T = 1, 2, 4 at A = 6, 8, 12

Date: 2026-12-19

First runs of our vLLM fork with the KV pin (`--kv-pin-ttl T`), against the stock closed-loop
sweep at 1,024 blocks (`docs/runs/m3-sweep-1.md`). One run per cell. Numbers only.

## Setup

| | |
|---|---|
| Model, GPU | as in `m3-sweep-1.md`: `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| vLLM | fork `sarvesh-halbe/vllm-kvlease`, branch `ttl-pin` at `c100caf` (v0.31.0 plus the KV pin) |
| Install | `~/kvlease-ttl-env`: the same packages as the stock venv `~/kvlease-env`, vLLM installed editable with `VLLM_USE_PRECOMPILED=1` from the PyPI 0.31.0 wheel (compiled kernels byte-identical to stock) |
| Run configs | `configs/runs/llama8b-awq-1024-ttl{0,1,2,4}.json`: the stock 1,024-block config plus `venv` and `kv_pin_ttl` |
| Server command | `~/kvlease-ttl-env/bin/vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024 --kv-pin-ttl T` |
| KV cache | B = 1,024 blocks of 16 tokens at every start ("Overriding num_gpu_blocks=... with num_gpu_blocks_override=1024", "GPU KV cache size: 16,384 tokens") |
| Workload | closed loop, `--agents A --workload-seed 1`: the same 48 jobs and 240 turns as the stock sweep, fresh filler seed per run, prefix cache reset before each run |
| Job labels | every request sends `vllm_xargs: {job_id, is_last_step}`; 192 of the 240 turns are not a job's last turn and can be pinned |
| kv-lease | branch `ttl-pin` at `8e1ef47` |

Pin rules in the fork: a finished non-last turn keeps its blocks until T seconds pass; a pin is kept
past T while the job's next turn is waiting; the job's next turn finishing drops the older pin;
running requests take pinned memory (earliest expiry first) before anything is preempted; a new
request that does not fit waits while pins hold memory, and pins give way to it only when nothing
is running.

Stock columns are the means of the three workload-seed-1 runs in `m3-sweep-1.md`.

## T = 0 check and the warm-up rule

At T = 0 the fork should match stock. Two A = 8 runs on the fork at T = 0:

| A = 8 | Hit rate | Prefill computed | Job time mean / p95 (s) | TTFT mean (ms) | Throughput (jobs/s) |
|---|---|---|---|---|---|
| Stock, 3 runs (min–max) | 50.1–50.2% | 263,002–263,640 | 18.01–18.02 / 26.25–26.27 | 449–455 | 0.418–0.419 |
| Fork T = 0, first run after server start | 49.0% | 269,486 | 18.21 / 26.21 | 487 | 0.413 |
| Fork T = 0, second run | 50.2% | 263,319 | 18.01 / 26.26 | 453 | 0.419 |

None of the stock A = 8 runs was the first run after a server start. Warm-up rule: after every
server start, one A = 8 run (workload seed 1) is made and left out of the results.

Warm-up runs, not used below:

| T | Hit rate | Prefill computed | Job time mean (s) | TTFT mean (ms) | Throughput (jobs/s) | Pins created / reused |
|---|---|---|---|---|---|---|
| 1 | 61.4% | 204,102 | 16.66 | 547 | 0.448 | 192 / 96 |
| 2 | 65.4% | 182,993 | 16.78 | 685 | 0.442 | 192 / 135 |
| 4 | 66.7% | 176,137 | 17.88 | 1,026 | 0.416 | 192 / 155 |

## Command

Run on the lab machine from `~/kv-lease` with `~/kvlease-env` active (the generator runs there;
`serve.py` starts the fork from the venv named in the config):

```bash
python -m kvlease.bench.serve configs/runs/llama8b-awq-1024-ttl$T.json
python -m kvlease.bench.run configs/runs/llama8b-awq-1024-ttl$T.json --agents 8 --workload-seed 1 \
  --out results/ttl$T-warmup.jsonl                      # warm-up, not measured
for A in 6 8 12; do
  python -m kvlease.bench.run configs/runs/llama8b-awq-1024-ttl$T.json --agents $A --workload-seed 1 \
    --out results/ttl$T-agents-$A.jsonl
done
```

## Results

Every run: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%. Prefill computed is
prompt tokens minus cached tokens, and equals prefix-cache queries minus hits from `/metrics` in
every run.

| A | T | Filler seed |
|---|---|---|
| 6 | 1 | 1339194113 |
| 6 | 2 | 1303318959 |
| 6 | 4 | 1520350158 |
| 8 | 1 | 1877335107 |
| 8 | 2 | 146423857 |
| 8 | 4 | 1683948873 |
| 12 | 1 | 129298119 |
| 12 | 2 | 524378572 |
| 12 | 4 | 1378919952 |

### A = 6

| | Hit rate | Prefill computed | Waiting mean | Preemptions | Job time mean / p95 (s) | TTFT mean (ms) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 70.4% | 156,645 | 0.02 | 0 | 13.74 / 20.37 | 223 | 0.422 |
| T = 1 | 74.0% | 137,559 | 0.02 | 0 | 13.43 / 19.79 | 195 | 0.434 |
| T = 2 | 74.7% | 133,971 | 0.02 | 0 | 13.31 / 19.42 | 193 | 0.437 |
| T = 4 | 76.3% | 125,056 | 0.02 | 0 | 13.09 / 19.11 | 187 | 0.444 |

### A = 8

| | Hit rate | Prefill computed | Waiting mean | Preemptions | Job time mean / p95 (s) | TTFT mean (ms) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 50.2% | 263,292 | 0.15 | 1.3 | 18.02 / 26.26 | 452 | 0.418 |
| T = 1 | 61.6% | 202,837 | 0.50 | 0 | 16.71 / 22.95 | 575 | 0.449 |
| T = 2 | 64.2% | 189,375 | 0.78 | 2 | 17.03 / 23.94 | 724 | 0.438 |
| T = 4 | 67.5% | 171,556 | 1.05 | 2 | 16.95 / 24.48 | 784 | 0.441 |

### A = 12

| | Hit rate | Prefill computed | Waiting mean | Preemptions | Job time mean / p95 (s) | TTFT mean (ms) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 8.1% | 485,671 | 2.34 | 3.7 | 33.40 / 44.81 | 2,189 | 0.339 |
| T = 1 | 35.9% | 338,593 | 5.23 | 1 | 32.40 / 45.65 | 3,588 | 0.350 |
| T = 2 | 26.8% | 387,030 | 7.96 | 0 | 49.48 / 69.51 | 7,459 | 0.233 |
| T = 4 | 18.3% | 432,039 | 8.79 | 0 | 58.53 / 78.55 | 9,414 | 0.199 |

### Pin counters

| A | T | Created | Reused | Released on expiry | Released under pressure | Released by next turn |
|---|---|---|---|---|---|---|
| 6 | 1 | 192 | 94 | 190 | 0 | 2 |
| 6 | 2 | 192 | 145 | 123 | 0 | 69 |
| 6 | 4 | 192 | 180 | 33 | 0 | 159 |
| 8 | 1 | 192 | 98 | 188 | 3 | 1 |
| 8 | 2 | 192 | 132 | 139 | 24 | 29 |
| 8 | 4 | 192 | 159 | 34 | 46 | 112 |
| 12 | 1 | 192 | 74 | 167 | 24 | 1 |
| 12 | 2 | 192 | 49 | 86 | 100 | 6 |
| 12 | 4 | 192 | 34 | 35 | 148 | 9 |

In every run the three release counts add up to the 192 pins created.

Files on the lab: `results/ttl0-agents-8{,-r2}.jsonl`, `results/ttl{1,2,4}-warmup.jsonl` and
`results/ttl{1,2,4}-agents-{6,8,12}.jsonl`, each with its `.workload.json`.
