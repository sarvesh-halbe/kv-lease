# Adaptive queue term 1: queue term on and off, no offload

Date: 2026-12-22 15:22 to 16:47

24 measured runs: A = 12 and 16, pause seeds 1–3, exponential pauses, no offload, each paired with
stock on the same A and pause seed. Plan and prediction: `docs/queue-term-plan.md`, section
"No-offload grid" (written before the runs; the offload prediction in the same file is for a grid not
run yet). Numbers only. Earlier runs: `overnight-1.md`.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-queue-term` at `446e245` (`ttl-offload-aware` plus `--kv-pin-queue-term` and `--kv-pin-queue-cap`), in `~/kvlease-ttl-env` |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 14 server starts |
| Workload | closed loop, `--agents A --workload-seed 1 --pause-seed P`: 48 jobs, 240 turns, 192 pinnable turns, exponential pauses with mean 1.47 s; fresh filler seed per run |
| kv-lease | branch `adaptive-queue` at `45135ea`, lab checkout `~/kv-lease-aq` |
| Script | [`results/sweep-queue-term.sh`](../../results/sweep-queue-term.sh), log `results/sweep-queue-term.out` (lab only) |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock | `llama8b-awq-1024.json` | none (stock vLLM) |
| Fixed T = 2 s + reorder | `llama8b-awq-1024-ttl2-reorder.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Adaptive + reorder, term off | `llama8b-awq-1024-adaptive-qoff-reorder.json` | `--kv-pin-ttl 0.0 --kv-pin-policy adaptive --kv-pin-ttl-max 4.0 --kv-pin-queue-cap 0.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Adaptive + reorder, term on | `llama8b-awq-1024-adaptive-q-reorder.json` | as term off, plus `--kv-pin-queue-term` (no cap) |

The reorder and max-wait settings are overnight-1's, for all three reorder configs. No config sets
`--kv-pin-benefit`; without offload the gain is priced as recompute.

Order, as in overnight-1: stock, then fixed T = 2 s, each with one server start and one A = 8 warm-up
with default pauses (not measured), then pause seeds 1, 2, 3 at A = 12 and 16. Then term off, then
term on: for each pause seed and A, a fresh server, an A = 8 warm-up on pause seed 4 (not measured),
one measured run, stop. The prefix cache is reset before every run. The script checked that no other
process was on the GPU before each start (it never had to wait), and started the stock server in
`~/kv-lease` again at the end (16:47:48).

Fork checkout: the lab could not reach GitHub, so `adaptive-queue` was pushed to `~/kv-lease` and
`ttl-queue-term` to `~/vllm-kvlease` and `~/vllm-kvlease-adaptive` over ssh, and checked out
detached. Before the switch both fork checkouts were on `ttl-adaptive` at `139152b`; both were
switched back after the runs.

Preconditions and checks:
- Before: the only compute process on the GPU was our stock server, which the script stopped.
- `vllm.__file__` resolved under `~/vllm-kvlease`; `--kv-pin-queue-term --kv-pin-queue-cap 0` parsed
  as `True 0.0`.
- Fork CPU tests in `~/vllm-kvlease-adaptive` at `446e245` (`test_kv_pin.py`, `test_kv_pin_adaptive.py`,
  `test_kv_pin_offload.py`, `test_kv_pin_queue.py`, `test_kv_reorder.py`): 110 passed.
- Every run, warm-ups included (38): 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%.
- Prefill computed equals prefix-cache queries minus GPU hits from `/metrics`.
- Every run's server command has the flags in the table above.
- Adaptive runs, warm-ups included: pins created + skipped = 192; the chosen-T histogram count equals
  pins created; created equals the sum of the three release counts. T = 2 runs: 192 created, equal
  to the sum of the release counts.
- Term on: each of the 6 fresh servers logged 384 `KV pin decision` lines (warm-up plus measured
  run); η was 0.830 to 0.832 at the end of each warm-up. Term off: 0 such lines. No server log has an
  ERROR line or a traceback.
- After: the only compute process on the GPU was the restarted stock server.

Hit rate is the GPU prefix-cache hit rate. Longest TTFT is client side (request sent to first
token), so it includes queue wait. Longest queue wait is the fork's `vllm:kv_queue_wait_max_seconds`.
Skipped counts turns where the adaptive policy chose T = 0. The chosen-T histogram uses the fork's
buckets (ttl_max · i/8). Q and η are read from the `KV pin decision` log lines: the first 192 lines
of each server log are the warm-up, the rest the measured run; mean Q and mean η are over the
measured run's 192 decisions.

## Results

### A = 12

Stock row: mean (min to max) over pause seeds 1–3. Other rows: mean paired difference from stock (min to max).

| | Job time mean (s) | Throughput (jobs/s) | Hit rate | Waiting mean | Longest TTFT (s) | TTFT mean (ms) | Job time p95 (s) | Prefill computed | Preemptions | Job time vs stock |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock | 33.76 (33.46 to 34.06) | 0.333 (0.327 to 0.336) | 7.8% (6.4% to 8.9%) | 2.46 (2.25 to 2.60) | 4.99 (4.70 to 5.25) | 2,268 (2,153 to 2,336) | 45.66 (44.49 to 46.74) | 487,232 (481,459 to 494,644) | 10.0 (7.0 to 14.0) | – |
| Fixed T = 2 s + reorder | -9.02 (-9.55 to -8.41) | +0.109 (+0.095 to +0.120) | +49.8 pp (+47.8 pp to +51.3 pp) | +0.98 (+0.90 to +1.07) | +13.58 (+8.92 to +16.26) | -279 (-303 to -242) | -11.28 (-12.77 to -9.62) | -263,442 (-270,909 to -252,450) | -6.7 (-9.0 to -5.0) | -26.7% (-28.0% to -24.9%) |
| Adaptive + reorder, term off | -4.16 (-5.11 to -2.79) | +0.042 (+0.025 to +0.050) | +21.4 pp (+15.7 pp to +25.7 pp) | +0.17 (+0.15 to +0.19) | +11.93 (+10.05 to +14.85) | -199 (-274 to -99) | -4.60 (-5.27 to -3.79) | -113,215 (-135,589 to -83,197) | -5.3 (-9.0 to -3.0) | -12.3% (-15.3% to -8.3%) |
| Adaptive + reorder, term on | -10.03 (-10.22 to -9.70) | +0.125 (+0.112 to +0.133) | +57.2 pp (+56.7 pp to +57.6 pp) | +1.16 (+1.04 to +1.28) | +12.29 (+9.61 to +14.13) | -254 (-276 to -219) | -10.00 (-10.62 to -8.92) | -302,327 (-304,403 to -299,777) | -10.0 (-14.0 to -7.0) | -29.7% (-30.4% to -28.7%) |

Per pause seed, job time mean (s):

| Config | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| Stock | 33.46 | 34.06 | 33.76 | 33.76 |
| Fixed T = 2 s + reorder | 24.36 | 24.51 | 25.35 | 24.74 |
| Adaptive + reorder, term off | 28.35 | 29.47 | 30.98 | 29.60 |
| Adaptive + reorder, term on | 23.29 | 23.84 | 24.06 | 23.73 |
| Term on vs term off | -17.9% | -19.1% | -22.3% | -19.8% |
| Term on vs T = 2 s | -4.4% | -2.7% | -5.1% | -4.1% |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Turns pinned of 192 | Skipped | Reused | Expired | Pressure | Next turn | Reorder moved | Longest queue wait (s) | Mean Q (s) | Mean η |
|---|---|---|---|---|---|---|---|---|---|---|
| Fixed T = 2 s + reorder | 192 (192 to 192) | 0 (0 to 0) | 134 (131 to 137) | 125 (119 to 133) | 32 (27 to 36) | 34 (25 to 46) | 171 (163 to 175) | 17.93 (13.53 to 20.15) | – | – |
| Adaptive + reorder, term off | 82 (77 to 91) | 110 (101 to 115) | 63 (51 to 74) | 35 (30 to 41) | 14 (9 to 21) | 33 (26 to 41) | 171 (157 to 180) | 16.47 (14.72 to 19.18) | – | – |
| Adaptive + reorder, term on | 189 (188 to 190) | 3 (2 to 4) | 158 (157 to 159) | 26 (17 to 31) | 50 (40 to 60) | 112 (107 to 117) | 174 (168 to 180) | 16.49 (13.94 to 18.68) | 1.53 (1.38 to 1.62) | 0.837 (0.836 to 0.837) |

Chosen-T histogram, Adaptive + reorder, term off (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 32 | 3 | 0 | 0 | 46 | 0 | 155 | 329 | 3.14, 3.25, 3.01 |

Chosen-T histogram, Adaptive + reorder, term on (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 7 | 0 | 0 | 0 | 15 | 0 | 544 | 10 | 3.92, 3.87, 3.95 |

Q and η in the measured run, term on (first decision, last decision, max Q):

| Pause seed | Q first (s) | Q last (s) | Q max (s) | η first | η last | η at end of warm-up |
|---|---|---|---|---|---|---|
| 1 | 1.03 | 1.38 | 1.52 | 0.838 | 0.835 | 0.830 |
| 2 | 0.93 | 1.85 | 1.98 | 0.838 | 0.836 | 0.830 |
| 3 | 1.03 | 1.77 | 1.88 | 0.838 | 0.835 | 0.830 |

### A = 16

Stock row: mean (min to max) over pause seeds 1–3. Other rows: mean paired difference from stock (min to max).

| | Job time mean (s) | Throughput (jobs/s) | Hit rate | Waiting mean | Longest TTFT (s) | TTFT mean (ms) | Job time p95 (s) | Prefill computed | Preemptions | Job time vs stock |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock | 44.40 (44.17 to 44.51) | 0.330 (0.320 to 0.335) | 6.3% (5.1% to 7.2%) | 5.71 (5.32 to 5.97) | 7.71 (7.30 to 8.01) | 4,305 (4,227 to 4,349) | 58.14 (57.95 to 58.46) | 495,043 (490,313 to 501,543) | 5.0 (4.0 to 6.0) | – |
| Fixed T = 2 s + reorder | -12.39 (-12.57 to -12.29) | +0.108 (+0.102 to +0.115) | +50.0 pp (+48.8 pp to +50.8 pp) | +0.77 (+0.72 to +0.81) | +17.72 (+16.05 to +20.08) | -877 (-911 to -855) | -12.38 (-14.43 to -10.70) | -264,391 (-268,437 to -257,680) | -3.7 (-4.0 to -3.0) | -27.9% (-28.5% to -27.6%) |
| Adaptive + reorder, term off | -3.23 (-3.39 to -3.12) | +0.017 (+0.011 to +0.021) | +11.1 pp (+9.5 pp to +12.0 pp) | -0.18 (-0.30 to -0.02) | +30.07 (+28.62 to +32.84) | -359 (-383 to -336) | +0.92 (-5.57 to +4.44) | -58,577 (-63,502 to -49,970) | -0.3 (-2.0 to +1.0) | -7.3% (-7.7% to -7.0%) |
| Adaptive + reorder, term on | -9.26 (-10.72 to -7.21) | +0.068 (+0.047 to +0.086) | +34.9 pp (+27.7 pp to +40.7 pp) | +0.35 (+0.21 to +0.55) | +20.57 (+18.60 to +22.93) | -698 (-772 to -556) | -8.26 (-9.41 to -6.59) | -184,554 (-215,013 to -146,440) | -1.7 (-3.0 to 0.0) | -20.9% (-24.1% to -16.2%) |

Per pause seed, job time mean (s):

| Config | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| Stock | 44.17 | 44.51 | 44.51 | 44.40 |
| Fixed T = 2 s + reorder | 31.60 | 32.19 | 32.22 | 32.00 |
| Adaptive + reorder, term off | 40.78 | 41.34 | 41.39 | 41.17 |
| Adaptive + reorder, term on | 34.33 | 33.79 | 37.30 | 35.14 |
| Term on vs term off | -15.8% | -18.3% | -9.9% | -14.6% |
| Term on vs T = 2 s | +8.6% | +5.0% | +15.8% | +9.8% |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Turns pinned of 192 | Skipped | Reused | Expired | Pressure | Next turn | Reorder moved | Longest queue wait (s) | Mean Q (s) | Mean η |
|---|---|---|---|---|---|---|---|---|---|---|
| Fixed T = 2 s + reorder | 192 (192 to 192) | 0 (0 to 0) | 133 (127 to 137) | 123 (119 to 126) | 38 (34 to 41) | 31 (26 to 35) | 176 (176 to 177) | 24.52 (22.15 to 27.19) | – | – |
| Adaptive + reorder, term off | 32 (30 to 34) | 160 (158 to 162) | 27 (25 to 31) | 9 (3 to 13) | 5 (4 to 7) | 18 (14 to 24) | 180 (176 to 184) | 36.93 (35.51 to 39.44) | – | – |
| Adaptive + reorder, term on | 127 (102 to 143) | 65 (49 to 90) | 99 (82 to 111) | 42 (39 to 47) | 33 (29 to 37) | 52 (34 to 64) | 180 (174 to 183) | 27.32 (25.34 to 29.83) | 1.27 (1.10 to 1.38) | 0.836 (0.836 to 0.837) |

Chosen-T histogram, Adaptive + reorder, term off (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 0 | 19 | 0 | 75 | 481 | 3.90, 3.54, 3.59 |

Chosen-T histogram, Adaptive + reorder, term on (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 12 | 24 | 0 | 0 | 0 | 80 | 0 | 266 | 194 | 3.36, 3.39, 3.44 |

Q and η in the measured run, term on (first decision, last decision, max Q):

| Pause seed | Q first (s) | Q last (s) | Q max (s) | η first | η last | η at end of warm-up |
|---|---|---|---|---|---|---|
| 1 | 0.94 | 1.58 | 1.66 | 0.838 | 0.837 | 0.832 |
| 2 | 0.93 | 1.67 | 1.73 | 0.838 | 0.835 | 0.830 |
| 3 | 0.93 | 1.33 | 1.34 | 0.838 | 0.837 | 0.830 |

## Criteria and prediction

From `queue-term-plan.md`, "No-offload grid". Job time is the mean over the three pause seeds.

| Criterion | A = 12 | A = 16 | Held |
|---|---|---|---|
| Term on beats term off on mean job time in every pause seed | −17.9%, −19.1%, −22.3% | −15.8%, −18.3%, −9.9% | yes, at both A |
| Term on within 3% of fixed T = 2 s + reorder (reported separately) | −4.1% (23.73 vs 24.74 s) | +9.8% (35.14 vs 32.00 s) | yes at A = 12, no at A = 16 |
| Prediction: term on pins more turns than overnight-1's adaptive + reorder (73 of 192 at A = 12, 30 at A = 16) | 189 (188 to 190) | 127 (102 to 143) | yes, at both A |
| Prediction: term on's mean job time lands between term off and fixed T = 2 s + reorder | 23.73 s, below both term off (29.60) and T = 2 s (24.74) | 32.00 < 35.14 < 41.17 s | no at A = 12, yes at A = 16 |

Against overnight-1 (fork `139152b`, same configs and order): fixed T = 2 s + reorder −26.7% vs
stock here and −26.7% there at A = 12, −27.9% here and −28.4% there at A = 16. Adaptive + reorder
with the term off: −12.3% here and −9.3% there at A = 12 (82 and 73 pins), −7.3% here and −6.7% there
at A = 16 (32 and 30 pins).

## Files

The raw files are not in Git. On the lab they are in `~/kv-lease-project/worktrees/kv-lease-aq/results/`
(moved there from `~/kv-lease-aq/results/` on 2026-12-22), and a checksummed copy is kept off the lab.
Measured runs `aq-{stock,t2,qoff,qon}-a{12,16}-p{1,2,3}.jsonl`; warm-ups `aq-{stock,t2}-fixed-warmup.jsonl`
and `aq-{qoff,qon}-a{A}-p{P}-warmup.jsonl`; server logs listed in `aq-server-logs.txt`; fork checkouts
before the switch in `fork-orig-branch.txt` and `fork-test-orig-branch.txt`. The sweep script is in
this repo at `results/sweep-queue-term.sh`. The figure in `docs/results.md` (`docs/plots/queue.png`) is
made from the measured runs by `python -m kvlease.bench.plot_results`.
