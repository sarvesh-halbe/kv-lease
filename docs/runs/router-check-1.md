# Router check 1: round-robin vs sticky over two 3B servers on one GPU

Date: 2026-12-21, 13:11 to 13:43

Two stock vLLM servers sharing one GPU, client-side routing, round-robin vs sticky, at A = 16 and
A = 24 agents in total, pause seeds 1 to 3: 12 measured runs plus one warm-up. Plan and
predictions: `docs/router-check-plan.md`. Numbers only.

## Setup

| | |
|---|---|
| Model, GPU | `casperhansen/llama-3.2-3b-instruct-awq`, two servers on 1x RTX 4070 Ti 12 GB |
| Servers | vLLM 0.31.0 in `~/kvlease-env`, ports 8001 and 8002, started by `python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json` |
| Server command | `vllm serve casperhansen/llama-3.2-3b-instruct-awq --port 800N --gpu-memory-utilization 0.45 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024` |
| KV cache | 1,024 blocks of 16 tokens on each server, as both servers reported |
| GPU memory | 4,954 MiB per server, 10,098 of 12,282 MiB in all (plan: ~5,140 per server) |
| Workload | closed loop, `--agents A --total-jobs 96 --pause-seed P`, workload seed 1: 96 jobs, 480 turns; no pins, no reorder, no offload |
| Routing | `--servers http://localhost:8001,http://localhost:8002 --route round-robin\|sticky` |
| kv-lease | branch `router` at `1c34dfe`, in a separate checkout `~/kv-lease-router` |
| Script | `results/router-check.sh` in `~/kv-lease-router`, log `results/router-check.out` |

The stock 8B server was stopped first, and the GPU was empty before the pair started. Before each
run the script checked that only the two 3B servers were on the GPU. Order, as in the plan:
warm-up sticky A = 16 pause seed 4 (not measured), then for A = 16 and then 24:
round-robin p1, sticky p1, sticky p2, round-robin p2, round-robin p3, sticky p3. Both servers ran
for the whole sequence without restarts; each run resets both prefix caches first.

Checks, every run including the warm-up: 96 of 96 jobs, 480 turns, 0 errors, first-turn hit rate
2.1%. Round-robin: 240 turns on each server. Sticky: 0 turns moved in on both servers. The two
policies of each pair have the same jobs in their `.workload.json` files. Total prefix-cache
queries, hits and preemptions equal the sum of the two servers' counters. Prefill computed equals
queries minus hits.

Waiting mean in the totals is the sum of the two servers' `vllm:num_requests_waiting` samples
(~1 s); per server it is that server's own. Turns moved in counts turns sent to a different server
from the job's previous turn.

## Results

### A = 16

Mean over pause seeds 1–3 (min to max):

| Policy | JCT mean (s) | JCT p95 (s) | TTFT mean (ms) | Jobs/s | Prefill computed | Hit rate | Preemptions | Waiting mean |
|---|---|---|---|---|---|---|---|---|
| round-robin | 23.92 (23.74 to 24.04) | 35.24 (35.02 to 35.47) | 841 (785 to 949) | 0.634 (0.623 to 0.647) | 811,857 (780,546 to 838,414) | 22.6% (20.0% to 25.5%) | 6.7 (5.0 to 8.0) | 1.07 (0.83 to 1.39) |
| sticky | 19.54 (19.26 to 19.79) | 28.01 (27.55 to 28.62) | 438 (384 to 469) | 0.775 (0.758 to 0.794) | 530,648 (487,698 to 555,288) | 49.4% (47.0% to 53.5%) | 5.3 (4.0 to 7.0) | 0.36 (0.30 to 0.40) |

Paired difference, round-robin minus sticky, per pause seed:

| Pause seed | JCT mean (s) | JCT p95 (s) | TTFT mean (ms) | Jobs/s | Prefill computed | Hit rate | Preemptions | Waiting mean | JCT mean, % of sticky |
|---|---|---|---|---|---|---|---|---|---|
| 1 | +4.47 | +7.67 | +489 | -0.149 | +267,652 | -25.5 pp | +0 | +0.99 | +22.8% |
| 2 | +4.18 | +6.40 | +315 | -0.126 | +283,126 | -27.0 pp | +3 | +0.45 | +21.1% |
| 3 | +4.48 | +7.60 | +405 | -0.147 | +292,848 | -27.9 pp | +1 | +0.69 | +23.2% |

Per server, mean over pause seeds 1–3 (min to max):

| Policy | Server | Turn share | Jobs started | Turns moved in | Hit rate | Prefill computed | Preemptions | Waiting mean |
|---|---|---|---|---|---|---|---|---|
| round-robin | 8001 | 50.0% (50.0% to 50.0%) | 45.7 (44.0 to 47.0) | 96 (83 to 105) | 23.5% (10.0% to 37.3%) | 403,131 (324,825 to 478,209) | 3.7 (3.0 to 5.0) | 0.61 (0.07 to 1.36) |
| round-robin | 8002 | 50.0% (50.0% to 50.0%) | 50.3 (49.0 to 52.0) | 91 (85 to 97) | 21.8% (14.0% to 34.6%) | 408,725 (338,401 to 455,721) | 3.0 (0.0 to 5.0) | 0.46 (0.03 to 0.92) |
| sticky | 8001 | 51.9% (51.9% to 52.1%) | 51.0 (51.0 to 51.0) | 0 (0 to 0) | 50.2% (47.1% to 56.0%) | 267,362 (236,305 to 283,881) | 3.3 (2.0 to 5.0) | 0.15 (0.11 to 0.19) |
| sticky | 8002 | 48.1% (47.9% to 48.1%) | 45.0 (45.0 to 45.0) | 0 (0 to 0) | 48.5% (46.9% to 50.8%) | 263,286 (251,393 to 271,407) | 2.0 (2.0 to 2.0) | 0.21 (0.16 to 0.27) |

### A = 24

Mean over pause seeds 1–3 (min to max):

| Policy | JCT mean (s) | JCT p95 (s) | TTFT mean (ms) | Jobs/s | Prefill computed | Hit rate | Preemptions | Waiting mean |
|---|---|---|---|---|---|---|---|---|
| round-robin | 35.64 (35.19 to 36.40) | 53.01 (50.23 to 55.37) | 2,695 (2,463 to 2,941) | 0.622 (0.607 to 0.631) | 932,862 (899,584 to 965,910) | 11.0% (7.9% to 14.2%) | 11.7 (10.0 to 13.0) | 6.36 (5.61 to 6.98) |
| sticky | 35.13 (34.99 to 35.21) | 48.29 (47.71 to 48.74) | 2,321 (2,275 to 2,360) | 0.641 (0.635 to 0.650) | 958,232 (952,132 to 966,279) | 8.6% (7.8% to 9.2%) | 15.7 (11.0 to 19.0) | 5.08 (4.94 to 5.31) |

Paired difference, round-robin minus sticky, per pause seed:

| Pause seed | JCT mean (s) | JCT p95 (s) | TTFT mean (ms) | Jobs/s | Prefill computed | Hit rate | Preemptions | Waiting mean | JCT mean, % of sticky |
|---|---|---|---|---|---|---|---|---|---|
| 1 | +0.21 | +1.49 | +103 | -0.006 | +9,626 | -0.9 pp | -5 | +0.30 | +0.6% |
| 2 | +1.19 | +5.01 | +613 | -0.028 | -33,187 | +3.2 pp | -9 | +2.04 | +3.4% |
| 3 | +0.12 | +7.66 | +407 | -0.020 | -52,548 | +5.0 pp | +2 | +1.50 | +0.4% |

Per server, mean over pause seeds 1–3 (min to max):

| Policy | Server | Turn share | Jobs started | Turns moved in | Hit rate | Prefill computed | Preemptions | Waiting mean |
|---|---|---|---|---|---|---|---|---|
| round-robin | 8001 | 50.0% (50.0% to 50.0%) | 53.3 (45.0 to 59.0) | 89 (80 to 99) | 19.4% (13.5% to 25.7%) | 413,892 (379,172 to 453,611) | 4.0 (2.0 to 7.0) | 0.71 (0.32 to 0.99) |
| round-robin | 8002 | 50.0% (50.0% to 50.0%) | 42.7 (37.0 to 51.0) | 99 (94 to 106) | 3.0% (2.2% to 3.5%) | 518,970 (512,299 to 524,200) | 7.7 (5.0 to 10.0) | 5.65 (4.62 to 6.17) |
| sticky | 8001 | 51.2% (50.8% to 51.9%) | 49.3 (48.0 to 50.0) | 0 (0 to 0) | 9.1% (7.5% to 11.1%) | 480,610 (468,062 to 490,758) | 8.0 (6.0 to 10.0) | 2.39 (2.23 to 2.59) |
| sticky | 8002 | 48.8% (48.1% to 49.2%) | 46.7 (46.0 to 48.0) | 0 (0 to 0) | 8.1% (7.2% to 9.0%) | 477,622 (473,275 to 484,070) | 7.7 (3.0 to 11.0) | 2.68 (2.62 to 2.72) |

## Predictions vs results

Predictions copied from `docs/router-check-plan.md`, unchanged. Measured is the mean over pause
seeds 1–3.

| A | Policy | Hit rate: full speed / half speed / measured | JCT (s): full / half / measured | Jobs/s: full / half / measured |
|---|---|---|---|---|
| 16 | round-robin | 25.1% / 23.6% / 22.6% | 10.91 / 18.76 / 23.92 | 1.32 / 0.79 / 0.634 |
| 16 | sticky | 51.9% / 48.7% / 49.4% | 9.94 / 15.79 / 19.54 | 1.44 / 0.94 / 0.775 |
| 24 | round-robin | 12.7% / 13.9% / 11.0% | 14.05 / 27.44 / 35.64 | 1.49 / 0.79 / 0.622 |
| 24 | sticky | 23.4% / 11.7% / 8.6% | 13.38 / 26.78 / 35.13 | 1.56 / 0.82 / 0.641 |

Warm-up (sticky, A = 16, pause seed 4, not measured): 96 of 96 jobs, JCT mean 19.65 s, hit rate 47.6%, jobs/s 0.778.

Where they agree and disagree:

- **A = 16 JCT gap.** Predicted: round-robin JCT 9% to 22% higher than sticky in every pause seed.
  Measured: +22.8%, +21.1% and +23.2%. Higher in every seed, but seeds 1 and 3 are above the top
  of the predicted range.
- **Support criterion.** Sticky has lower JCT and less prefill computed in all three A = 16 pairs
  (prefill +267,652, +283,126 and +292,848 tokens for round-robin). The criterion is met.
- **A = 24 JCT gap.** Predicted: 1% to 7% higher. Measured: +0.6%, +3.4% and +0.4%. Seeds 1 and 3
  are below 1%; seed 2 is inside the range.
- **A = 24 hit rates.** Predicted: sticky 23.4% (full speed) or 11.7% (half speed), round-robin
  12.7% or 13.9%. Measured: sticky 8.6%, round-robin 11.0%. Both are below both predictions, and
  sticky's hit rate is below round-robin's in seeds 2 and 3. In those seeds, round-robin computed
  less prefill (−33,187 and −52,548 tokens).
- **Absolute speed.** The plan expected the truth between the full-speed and half-speed columns.
  Measured JCT is above the half-speed value in all four cells (23.92 vs 18.76, 19.54 vs 15.79,
  35.64 vs 27.44, 35.13 vs 26.78 s), and jobs/s is below the half-speed value in all four (0.634
  vs 0.79, 0.775 vs 0.94, 0.622 vs 0.79, 0.641 vs 0.82).
- **A = 16 hit rates.** Sticky 49.4% is between the half-speed and full-speed predictions (48.7%,
  51.9%). Round-robin 22.6% is below both (23.6%, 25.1%).
- **A = 24 per server, round-robin.** Server 8002 had a hit rate of 3.0% and a waiting mean of
  5.65. Server 8001 had 19.4% and 0.71 with the same turn share. The simulator gives no
  per-server prediction.

## Files

Results on the lab, in `~/kv-lease-router/results/`: `route-{round-robin|sticky}-a{A}-p{P}.jsonl`
and `.workload.json`, warm-up `route-sticky-a16-p4.jsonl`, server start log `serve-pair.out`.
Each run record holds the route, both servers' settings, and the `/metrics` before/after diff in
total and per server.
