# Offload-aware adaptive TTL: A = 12 and 16 at 20 GiB, A = 12 at 2 GiB

Date: 2026-12-21, 14:34 to 15:41

The plan in `docs/offload-aware-plan.md`: stock + offload, adaptive + reorder + offload (auto benefit)
and pin + reorder + offload (T = 2), at A = 12 and A = 16, exponential pauses, pause seeds 1, 2 and
3: 18 measured runs. Added: a 2 GiB offload case at A = 12, pause seeds 1–3, with stock + offload and
adaptive + reorder + offload (auto): 6 more measured runs. Every config is paired with stock + offload
at the same offload size, A and pause seed. Numbers only.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-offload-aware` at `bb3a36c`, in `~/kvlease-ttl-env` |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 12 server starts |
| Workload | closed loop, `--agents A --workload-seed 1 --pause-seed P`: 48 jobs, 240 turns, 192 pinnable turns; exponential pauses, mean 1.47 s; fresh filler seed per run |
| kv-lease | branch `offload-aware` at `a35b235` (the plan's commit plus the 2 GiB adaptive config) |
| Script | `results/sweep-offload-aware.sh` in `~/kv-lease-offload-aware` on the lab, log `results/sweep-offload-aware.out` |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock + offload | `llama8b-awq-1024-offload20.json` | stock vLLM with `--kv-offloading-size 20` |
| Adaptive + reorder + offload (auto) | `llama8b-awq-1024-adaptive-reorder-mw5-offload20.json` | `--kv-pin-policy adaptive --kv-pin-ttl-max 4.0 --kv-pin-benefit auto --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |
| Pin + reorder + offload (T = 2) | `llama8b-awq-1024-ttl2-reorder-mw5-offload20.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |
| Stock + offload (2 GiB) | `llama8b-awq-1024-offload2.json` | stock vLLM with `--kv-offloading-size 2` |
| Adaptive + reorder + offload (auto, 2 GiB) | `llama8b-awq-1024-adaptive-reorder-mw5-offload2.json` | as the 20 GiB adaptive, with `--kv-offloading-size 2` |

Order, as in the plan's script: stock + offload, then T = 2, each with one server start, one A = 8
warm-up on pause seed 4 (not measured), then A = 12 and 16 for pause seeds 1–3. Then adaptive: for
each A and pause seed, a fresh server, a warm-up at the same A on pause seed 4 (not measured), one
measured run, stop. The 2 GiB block was added to the script just before `echo SWEEP DONE`: stock +
offload (2 GiB) with one start and one A = 8 warm-up, then pause seeds 1–3 at A = 12; then adaptive
(2 GiB) with a fresh server and an A = 12 seed-4 warm-up before each measured run. The prefix cache
and its CPU copy are reset before every run.

Fork checkout: the lab's `~/vllm-kvlease` has upstream vLLM as `origin` and no credentials for the
private fork, so step 2's `git fetch origin ttl-offload-aware` failed. The branch was pushed to
`~/vllm-kvlease` and `~/vllm-kvlease-adaptive` over ssh from a clone of the fork instead, verified
as `bb3a36c6edc74fd8a270e0a3f41b40fbaf925bbc`, and checked out detached. Before the switch
`~/vllm-kvlease` was on `ttl-adaptive` at `139152b`; it was switched back after the runs.

Preconditions and checks:
- Before: nvidia-smi showed no compute process, port 8000 did not answer, and `~/vllm-kvlease` had
  no uncommitted changes to tracked files.
- `vllm.__file__` resolved under `~/vllm-kvlease`, and `--kv-pin-benefit auto` parsed as `auto`.
- Fork CPU tests in `~/vllm-kvlease-adaptive` at `bb3a36c`: 86 passed.
- Every run, warm-ups included: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%.
  Offload stored and loaded bytes are above 0 in every measured run.
- Prefill computed equals prefix-cache queries minus GPU hits minus CPU hits from `/metrics`.
- Adaptive runs: the run record's server command has `--kv-pin-benefit auto`; pins created +
  skipped = 192; the chosen-T histogram count equals pins created; created equals the sum of the
  three release counts. T = 2 runs: 192 created, equal to the sum of the release counts.
- No server log has a "using recompute" warning. `grep -l "cudaHostRegister failed" results/*.log`:
  no hits.
- Reload speed, `offload_load_s / offload_load_bytes × 131,072`, per run: 4.90e-06 to 4.95e-06 s/token
  over all 24 measured runs (mean 4.91e-06). The prediction assumed 1.15e-5.
- After: nvidia-smi showed no compute process.

## 20 GiB, A = 12

Paired difference vs stock + offload, same pause seed:

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) | Job time mean vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload, mean (min to max) | 74.5% (74.5% to 74.6%) | 134,525 (134,444 to 134,566) | 1.55 (1.48 to 1.60) | 5.7 (4.0 to 7.0) | 755 (725 to 777) | 4,228 (4,224 to 4,230) | 18.23 (17.86 to 18.76) | 26.10 (24.68 to 27.56) | 0.600 (0.562 to 0.625) | – |
| Adaptive + reorder + offload (auto) | +0.2 pp (+0.2 pp to +0.3 pp) | -1,253 (-1,716 to -844) | +0.27 (+0.07 to +0.52) | +1.3 (-2.0 to +4.0) | +123 (+79 to +158) | 0 (-3 to +5) | +0.39 (+0.27 to +0.54) | -0.41 (-1.61 to +0.93) | -0.011 (-0.017 to -0.004) | +2.2% (+1.5% to +3.0%) |
| Pin + reorder + offload (T = 2) | +1.5 pp (+1.5 pp to +1.6 pp) | -8,189 (-8,611 to -7,879) | +1.99 (+1.59 to +2.34) | -4.7 (-7.0 to -2.0) | +914 (+813 to +1,065) | +2,524 (+2,153 to +3,020) | +3.06 (+2.67 to +3.61) | +4.55 (+3.58 to +5.49) | -0.095 (-0.105 to -0.076) | +16.9% (+14.2% to +20.2%) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored / loaded (GiB) | Reload (s/token) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 14.4% (13.5% to 15.0%) | 74.5% (74.5% to 74.6%) | 318,048 (314,672 to 322,704) | 16.47 (16.47 to 16.47) / 38.90 (38.44 to 39.51) | 4.90e-06 (4.90e-06 to 4.90e-06) |
| Adaptive + reorder + offload (auto) | 53 (49 to 58) | 139 (134 to 143) | 44 (42 to 46) | 6 (2 to 11) | 12 (6 to 21) | 35 (31 to 38) | 92,144 (91,696 to 92,720) | 93 (81 to 106) | 0 (0 to 0) | 3.84 (3.83 to 3.84) | 20.9% (20.4% to 21.2%) | 74.8% (74.7% to 74.9%) | 284,997 (283,616 to 286,832) | 16.47 (16.47 to 16.47) / 35.44 (35.20 to 35.57) | 4.91e-06 (4.90e-06 to 4.91e-06) |
| Pin + reorder + offload (T = 2) | 192 (192 to 192) | 0 (0 to 0) | 127 (121 to 132) | 100 (84 to 116) | 51 (35 to 66) | 41 (40 to 42) | 269,307 (257,520 to 281,616) | 153 (149 to 157) | 24 (18 to 33) | 6.51 (5.99 to 7.04) | 53.8% (52.6% to 56.0%) | 76.1% (76.0% to 76.2%) | 118,005 (106,640 to 124,080) | 16.47 (16.47 to 16.47) / 14.65 (13.02 to 15.60) | 4.92e-06 (4.91e-06 to 4.94e-06) |

Chosen-T histogram, Adaptive + reorder + offload (auto) (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 159 | 417 | 4.00, 4.00, 4.00 |

## 20 GiB, A = 16

Paired difference vs stock + offload, same pause seed:

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) | Job time mean vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload, mean (min to max) | 74.3% (74.2% to 74.3%) | 135,843 (135,574 to 136,229) | 4.35 (3.77 to 4.74) | 6.3 (2.0 to 14.0) | 1,687 (1,610 to 1,729) | 5,441 (5,438 to 5,445) | 23.20 (23.04 to 23.49) | 31.88 (31.11 to 32.58) | 0.608 (0.577 to 0.628) | – |
| Adaptive + reorder + offload (auto) | +0.1 pp (+0.1 pp to +0.2 pp) | -762 (-1,024 to -446) | -0.18 (-0.38 to 0.00) | +1.0 (-8.0 to +7.0) | -50 (-71 to -33) | +703 (+616 to +868) | -0.24 (-0.29 to -0.13) | -1.02 (-2.45 to +0.81) | +0.005 (-0.005 to +0.012) | -1.0% (-1.3% to -0.5%) |
| Pin + reorder + offload (T = 2) | +1.2 pp (+1.2 pp to +1.3 pp) | -6,481 (-6,718 to -6,359) | +3.39 (+3.20 to +3.52) | -3.7 (-9.0 to 0.0) | +1,878 (+1,830 to +1,915) | +4,317 (+3,527 to +5,153) | +7.25 (+6.93 to +7.74) | +12.31 (+10.12 to +13.97) | -0.140 (-0.152 to -0.131) | +31.3% (+30.1% to +33.6%) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored / loaded (GiB) | Reload (s/token) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 6.9% (5.1% to 8.0%) | 74.3% (74.2% to 74.3%) | 356,309 (350,496 to 365,488) | 16.47 (16.47 to 16.47) / 43.74 (43.03 to 45.02) | 4.90e-06 (4.90e-06 to 4.90e-06) |
| Adaptive + reorder + offload (auto) | 21 (17 to 28) | 171 (164 to 175) | 20 (17 to 25) | 3 (3 to 4) | 1 (0 to 2) | 17 (14 to 22) | 46,123 (39,056 to 56,064) | 151 (139 to 158) | 14 (12 to 15) | 5.86 (5.70 to 6.13) | 11.6% (10.2% to 13.3%) | 74.4% (74.4% to 74.5%) | 332,005 (323,744 to 339,312) | 16.47 (16.47 to 16.47) / 41.76 (40.76 to 42.54) | 4.90e-06 (4.90e-06 to 4.90e-06) |
| Pin + reorder + offload (T = 2) | 192 (192 to 192) | 0 (0 to 0) | 86 (82 to 90) | 81 (80 to 82) | 84 (77 to 89) | 27 (23 to 33) | 184,763 (178,768 to 191,568) | 136 (127 to 151) | 104 (93 to 111) | 9.35 (8.86 to 10.17) | 38.2% (37.4% to 39.2%) | 75.5% (75.5% to 75.6%) | 197,349 (192,352 to 201,552) | 16.47 (16.47 to 16.47) / 24.71 (24.11 to 25.72) | 4.94e-06 (4.93e-06 to 4.95e-06) |

Chosen-T histogram, Adaptive + reorder + offload (auto) (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 0 | 0 | 0 | 1 | 0 | 61 | 512 | 3.83, 3.73, 4.00 |

## 2 GiB, A = 12

Paired difference vs stock + offload (2 GiB), same pause seed:

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) | Job time mean vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload (2 GiB), mean (min to max) | 26.0% (23.6% to 29.7%) | 391,267 (371,458 to 403,671) | 2.31 (2.20 to 2.42) | 5.7 (5.0 to 7.0) | 1,866 (1,800 to 1,917) | 4,942 (4,757 to 5,058) | 29.53 (28.42 to 30.46) | 40.82 (40.02 to 41.88) | 0.378 (0.359 to 0.393) | – |
| Adaptive + reorder + offload (auto, 2 GiB) | +8.4 pp (+7.1 pp to +9.9 pp) | -44,537 (-52,312 to -37,406) | +0.11 (+0.05 to +0.14) | -0.3 (-1.0 to +1.0) | -56 (-111 to +13) | +1,392 (+991 to +2,042) | -1.53 (-1.89 to -1.22) | -3.75 (-4.28 to -3.23) | +0.017 (+0.013 to +0.024) | -5.2% (-6.4% to -4.3%) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored / loaded (GiB) | Reload (s/token) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload (2 GiB) | – | – | – | – | – | – | – | – | – | – | 9.6% (8.7% to 10.8%) | 26.0% (23.6% to 29.7%) | 86,720 (76,544 to 99,760) | 45.63 (44.10 to 47.01) / 10.65 (9.38 to 12.20) | 4.91e-06 (4.90e-06 to 4.91e-06) |
| Adaptive + reorder + offload (auto, 2 GiB) | 45 (44 to 45) | 147 (147 to 148) | 38 (37 to 39) | 10 (7 to 13) | 13 (5 to 18) | 21 (17 to 26) | 80,224 (80,016 to 80,512) | 128 (117 to 145) | 10 (7 to 14) | 5.80 (5.72 to 5.88) | 19.9% (18.8% to 20.8%) | 34.4% (31.9% to 36.8%) | 76,805 (69,376 to 84,368) | 43.48 (40.88 to 45.34) / 9.75 (8.51 to 10.73) | 4.91e-06 (4.91e-06 to 4.92e-06) |

Chosen-T histogram, Adaptive + reorder + offload (auto, 2 GiB) (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 0 | 0 | 0 | 4 | 0 | 128 | 442 | 3.85, 3.88, 4.00 |

## Prediction vs result

Job time mean, s, mean of pause seeds 1–3 (min to max), and the change vs stock + offload. The
predicted columns are copied from `docs/offload-aware-plan.md`. Measured "vs stock + offload" here
is the ratio of the means; the paired tables above give the mean of per-seed ratios (+16.9% for
T = 2 at A = 12).

| | A = 12 predicted | vs stock + offload, predicted | A = 12 measured | vs stock + offload, measured | A = 16 predicted | vs stock + offload, predicted | A = 16 measured | vs stock + offload, measured |
|---|---|---|---|---|---|---|---|---|
| Stock + offload | 17.23 (16.91 to 17.83) | – | 18.23 (17.86 to 18.76) | – | 21.53 (21.26 to 22.00) | – | 23.20 (23.04 to 23.49) | – |
| Adaptive + reorder + offload (auto) | 17.91 (17.65 to 18.34) | +4.0% | 18.62 (18.13 to 19.14) | +2.2% | 21.57 (21.10 to 22.11) | +0.2% | 22.96 (22.74 to 23.37) | -1.0% |
| Pin + reorder + offload (T = 2) | 21.67 (21.64 to 21.70) | +25.8% | 21.29 (20.98 to 21.47) | +16.8% | 27.72 (26.94 to 28.37) | +28.7% | 30.45 (29.96 to 30.81) | +31.2% |
| *Not run: adaptive + reorder + offload, recompute benefit* | 18.85 | +9.4% | – | – | 21.81 | +1.3% | – | – |

| Predicted point | Measured | Held? |
|---|---|---|
| 1. At A = 16 adaptive within ±2% of stock + offload; at A = 12 +1% to +7%; it will not beat stock + offload | A = 16: −1.0% (−1.3% to −0.5%). A = 12: +2.2% (+1.5% to +3.0%). At A = 16 it was faster than stock + offload on all three seeds | Partly: both ranges held; "will not beat" did not hold at A = 16 |
| 2. 15–20% lower job time than T = 2 at both A | A = 12: −12.5% (per seed −15.6%, −11.3%, −10.7%). A = 16: −24.6% (−24.1%, −26.1%, −23.6%) | No: below the range at A = 12, above it at A = 16 |
| 3. About 57 pins / 135 skips at A = 12, 22 / 170 at A = 16; created + skipped = 192; every chosen T is 4.0 s | A = 12: 53 / 139. A = 16: 21 / 171. Created + skipped = 192 in every run. A = 12: all 159 pins at 4.0 s. A = 16: 61 of 64 pins at 4.0 s, 2 at ≤ 1.0 s, 1 at ≤ 3.0 s | Partly: counts and the sum held; "every T is 4.0 s" did not hold at A = 16 |
| 4. GPU + CPU hit within 1 point of stock + offload (about 75%); GPU-only about 24% vs 16% at A = 12 | GPU + CPU: 74.8% vs 74.5% (A = 12), 74.4% vs 74.3% (A = 16). GPU-only at A = 12: 20.9% vs 14.4% | Partly: GPU + CPU held; GPU-only values below the predicted 24% vs 16% |
| 5. Reload speed near 1.15e-5 s/token | 4.91e-06 s/token (4.90e-06 to 4.95e-06), no `cudaHostRegister` failures | No: 2.3× faster than assumed |

Stated falsification test: adaptive more than 7% slower than stock + offload at A = 12 (measured
+2.2%), or not at least 10% faster than T = 2 at both A (measured 12.5% and 24.6%; smallest single
seed 10.7%). Neither condition was met.

Absolute times: stock + offload measured 18.23 s at A = 12 and 23.20 s at A = 16, vs 17.23 s and
21.53 s from the simulator.
