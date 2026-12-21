# Overnight 1: adaptive pin TTL, fixed T, reorder and CPU offload

Date: 2026-12-20 19:49 to 2026-12-21 00:28

93 measured runs, each paired with stock on the same A and pause seed (1, 2, 3). Exponential
pauses at A = 6, 8, 12, 16; mix pauses at A = 8 and 12; CPU offload at A = 8 and 12 (exponential).
Numbers only. Earlier runs: `ablation-1.md`, `ttl-sweep-2.md`.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-adaptive` at `139152b` (v0.31.0 plus the KV pin, `--kv-reorder` and `--kv-pin-policy adaptive`), in `~/kvlease-ttl-env` |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 42 server starts |
| Workload | closed loop, `--agents A --workload-seed 1 --pause-seed P --pause-dist D`: 48 jobs, 240 turns, 192 pinnable turns; fresh filler seed per run |
| Pauses | exp: exponential, mean 1.47 s. mix: 70% exponential with mean 0.3 s, 30% exponential with mean 4.2 s, drawn from the pause seed |
| kv-lease | branch `ttl-pin` at `e69850a` |
| Script | `results/sweep-overnight.sh` with `OFFLOAD=1` on the lab, log `results/sweep-overnight.out` |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock | `llama8b-awq-1024.json` | none (stock vLLM) |
| Fixed T = 2 + reorder | `llama8b-awq-1024-ttl2-reorder.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Best fixed + reorder, A = 6 | `llama8b-awq-1024-ttl4-reorder.json` | `--kv-pin-ttl 4.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Best fixed + reorder, A = 8 | `llama8b-awq-1024-ttl1-reorder.json` | `--kv-pin-ttl 1.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Best fixed + reorder, A = 12, 16 | `llama8b-awq-1024-ttl0.5-reorder.json` | `--kv-pin-ttl 0.5 --kv-reorder --kv-reorder-max-wait 0.0` |
| Adaptive | `llama8b-awq-1024-adaptive.json` | `--kv-pin-ttl 0.0 --kv-pin-policy adaptive --kv-pin-ttl-max 4.0` |
| Adaptive + reorder | `llama8b-awq-1024-adaptive-reorder.json` | `--kv-pin-ttl 0.0 --kv-pin-policy adaptive --kv-pin-ttl-max 4.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Adaptive + reorder, max-wait 5 s | `llama8b-awq-1024-adaptive-reorder-mw5.json` | as above with `--kv-reorder-max-wait 5.0` |
| Stock + offload | `llama8b-awq-1024-offload20.json` | stock vLLM with `--kv-offloading-size 20` |
| Pin + reorder + offload, A = 8 | `llama8b-awq-1024-ttl1-reorder-offload20.json` | `--kv-pin-ttl 1.0 --kv-reorder --kv-reorder-max-wait 0.0 --kv-offloading-size 20` |
| Pin + reorder + offload, A = 12 | `llama8b-awq-1024-ttl0.5-reorder-offload20.json` | `--kv-pin-ttl 0.5 --kv-reorder --kv-reorder-max-wait 0.0 --kv-offloading-size 20` |

Order: stock, fixed T = 2 + reorder, best fixed + reorder (T = 4, 1, 0.5), stock + offload, pin +
reorder + offload (T = 1, 0.5), adaptive, adaptive + reorder, adaptive + reorder max-wait 5 s.
Fixed and stock configs: one server start, one A = 8 warm-up with default pauses (not measured),
then pause seed 1, 2, 3, with every cell of that config inside each seed; exp and mix cells share
one stock server. Adaptive configs: server restart and an A = 8 warm-up on pause seed 4 with the
same pause distribution as the measured run, before every measured run. The prefix cache (and the
CPU copy, with offload) is reset before every run. The script checked that no other process was
on the GPU before each start and started the stock server again at the end (00:28:54).

Offload check before the sweep (`check_offload.py`, A = 12, pause seed 1, stock + offload against
`abl-stock-a12-p1`): same jobs and pauses, 0 failed jobs, stored 16.47 GiB, loaded 39.46 GiB,
GPU + CPU hit rate 74.6% (GPU 13.6%) against 8.1% for stock. Passed, so offload is included.

Every run: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%. Prefill computed equals
prefix-cache queries minus GPU hits minus CPU hits from `/metrics`; pins created equals the sum of
the three release counts; pins created plus skipped equals 192; the chosen-T histogram count equals
pins created.

Hit rate is GPU + CPU (`total_hit_rate`) for offload configs and GPU only otherwise; the counters
tables give the GPU hit rate alone. Longest TTFT is client side (request sent to first token).
Longest queue wait is the fork's `vllm:kv_queue_wait_max_seconds`. Skipped counts turns where the
adaptive policy chose T = 0. The chosen-T histogram uses the fork's buckets (ttl_max · i/8).

In the results tables, the stock row is mean (min to max) over pause seeds 1–3, and every other
row is the mean paired difference from stock at the same A and pause seed (min to max).

## Results

### Exponential pauses, A = 6

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 70.6% (69.8% to 71.4%) | 155,360 (150,958 to 159,635) | 0.02 (0.02 to 0.02) | 0.0 (0.0 to 0.0) | 217 (201 to 228) | 1,787 (1,786 to 1,789) | 13.69 (13.22 to 14.43) | 19.79 (17.56 to 22.35) | 0.423 (0.395 to 0.443) |
| Fixed T = 2 + reorder | +4.9 pp (+3.8 pp to +6.1 pp) | -25,730 (-32,138 to -19,913) | 0.00 (0.00 to 0.00) | 0.0 (0.0 to 0.0) | -34 (-46 to -19) | -3 (-3 to -2) | -0.57 (-0.70 to -0.41) | -0.61 (-1.11 to -0.34) | +0.017 (+0.012 to +0.022) |
| Best fixed + reorder (T = 4) | +5.9 pp (+5.1 pp to +7.2 pp) | -31,031 (-37,910 to -26,777) | 0.00 (0.00 to 0.00) | 0.0 (0.0 to 0.0) | -37 (-52 to -17) | 0 (-2 to +1) | -0.66 (-0.89 to -0.54) | -0.51 (-0.66 to -0.43) | +0.021 (+0.016 to +0.026) |
| Adaptive | +6.0 pp (+5.3 pp to +7.2 pp) | -31,472 (-37,970 to -27,989) | +0.01 (0.00 to +0.03) | +0.3 (0.0 to +1.0) | -39 (-51 to -27) | -1 (-3 to +1) | -0.67 (-0.88 to -0.56) | -0.45 (-0.64 to -0.30) | +0.020 (+0.016 to +0.027) |
| Adaptive + reorder | +6.0 pp (+5.3 pp to +7.2 pp) | -31,473 (-37,904 to -28,037) | 0.00 (0.00 to 0.00) | +0.3 (0.0 to +1.0) | -38 (-52 to -22) | 0 (-2 to +2) | -0.68 (-0.88 to -0.55) | -0.48 (-0.65 to -0.39) | +0.020 (+0.017 to +0.027) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 70.6% (69.8% to 71.4%) | – | – |
| Fixed T = 2 + reorder | 192 (192 to 192) | 0 (0 to 0) | 146 (141 to 151) | 132 (131 to 133) | 0 (0 to 0) | 60 (59 to 61) | 311,355 (300,528 to 321,200) | 3 (2 to 3) | 0 (0 to 0) | 0.65 (0.65 to 0.65) | 75.5% (75.2% to 75.9%) | – | – |
| Best fixed + reorder (T = 4) | 192 (192 to 192) | 0 (0 to 0) | 182 (177 to 185) | 28 (23 to 34) | 2 (0 to 6) | 162 (152 to 169) | 385,387 (376,128 to 390,848) | 3 (1 to 5) | 0 (0 to 0) | 0.65 (0.65 to 0.65) | 76.5% (75.6% to 77.0%) | – | – |
| Adaptive | 192 (192 to 192) | 0 (0 to 0) | 182 (179 to 184) | 27 (22 to 34) | 2 (0 to 5) | 163 (153 to 170) | 386,229 (380,512 to 389,184) | 0 (0 to 0) | 0 (0 to 0) | 0.65 (0.65 to 0.65) | 76.6% (76.0% to 77.0%) | – | – |
| Adaptive + reorder | 192 (192 to 192) | 0 (0 to 0) | 182 (178 to 184) | 26 (22 to 33) | 2 (0 to 5) | 164 (154 to 170) | 385,600 (377,984 to 389,632) | 2 (1 to 3) | 0 (0 to 0) | 0.65 (0.65 to 0.65) | 76.6% (76.0% to 77.0%) | – | – |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 576 | 0 | 4.00, 4.00, 4.00 |
| Adaptive + reorder | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 576 | 0 | 4.00, 4.00, 4.00 |

### Exponential pauses, A = 8

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 48.6% (46.7% to 50.8%) | 271,877 (260,232 to 281,589) | 0.10 (0.04 to 0.15) | 1.0 (0.0 to 2.0) | 446 (378 to 500) | 2,325 (2,324 to 2,326) | 18.23 (18.09 to 18.30) | 26.05 (24.22 to 27.18) | 0.412 (0.397 to 0.421) |
| Fixed T = 2 + reorder | +16.7 pp (+14.0 pp to +19.2 pp) | -88,427 (-101,441 to -73,967) | +0.39 (+0.35 to +0.46) | -0.7 (-1.0 to 0.0) | +91 (+64 to +136) | +2,627 (+2,241 to +3,383) | -1.94 (-2.31 to -1.45) | -2.31 (-2.84 to -1.42) | +0.046 (+0.034 to +0.053) |
| Best fixed + reorder (T = 1) | +10.6 pp (+8.9 pp to +13.0 pp) | -55,971 (-68,914 to -47,079) | +0.21 (+0.18 to +0.27) | +1.0 (0.0 to +2.0) | +59 (+47 to +73) | +1,335 (+1,087 to +1,504) | -1.36 (-1.62 to -1.16) | -1.79 (-2.83 to -1.25) | +0.030 (+0.026 to +0.033) |
| Adaptive | +16.9 pp (+16.4 pp to +17.3 pp) | -89,392 (-91,348 to -86,752) | +0.65 (+0.50 to +0.84) | 0.0 (-1.0 to +1.0) | +280 (+247 to +340) | +374 (+83 to +549) | -1.48 (-1.76 to -1.23) | -2.09 (-3.91 to +0.43) | +0.037 (+0.026 to +0.051) |
| Adaptive + reorder | +19.1 pp (+14.8 pp to +22.9 pp) | -100,745 (-120,836 to -78,069) | +0.46 (+0.35 to +0.58) | +0.3 (-1.0 to +1.0) | +95 (+55 to +137) | +1,647 (+871 to +2,479) | -2.17 (-2.54 to -1.54) | -3.16 (-4.24 to -2.50) | +0.055 (+0.036 to +0.068) |
| Stock + offload | +27.2 pp (+25.1 pp to +29.0 pp) | -143,893 (-153,412 to -132,720) | +0.09 (+0.07 to +0.12) | -0.3 (-2.0 to +1.0) | -186 (-237 to -134) | +2 (+1 to +4) | -3.87 (-4.26 to -3.32) | -5.69 (-6.62 to -4.93) | +0.103 (+0.080 to +0.115) |
| Pin + reorder + offload (T = 1) | +27.6 pp (+25.4 pp to +29.4 pp) | -145,741 (-155,212 to -133,969) | +0.21 (+0.14 to +0.26) | -0.3 (-2.0 to +1.0) | -122 (-147 to -95) | +8 (0 to +20) | -3.74 (-3.96 to -3.31) | -5.55 (-6.72 to -4.79) | +0.100 (+0.077 to +0.118) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 48.6% (46.7% to 50.8%) | – | – |
| Fixed T = 2 + reorder | 192 (192 to 192) | 0 (0 to 0) | 142 (138 to 146) | 137 (135 to 139) | 12 (10 to 14) | 42 (40 to 44) | 301,931 (293,392 to 308,976) | 61 (53 to 67) | 0 (0 to 0) | 4.18 (3.87 to 4.70) | 65.3% (64.8% to 65.9%) | – | – |
| Best fixed + reorder (T = 1) | 192 (192 to 192) | 0 (0 to 0) | 94 (92 to 95) | 184 (182 to 185) | 5 (4 to 6) | 3 (3 to 4) | 202,800 (200,928 to 203,888) | 34 (24 to 40) | 0 (0 to 0) | 2.70 (2.55 to 2.82) | 59.1% (58.0% to 59.8%) | – | – |
| Adaptive | 179 (173 to 183) | 13 (9 to 19) | 153 (148 to 161) | 33 (26 to 39) | 35 (30 to 46) | 110 (104 to 118) | 323,856 (310,496 to 339,696) | 0 (0 to 0) | 0 (0 to 0) | 2.28 (1.98 to 2.45) | 65.5% (63.1% to 68.0%) | – | – |
| Adaptive + reorder | 189 (188 to 190) | 3 (2 to 4) | 160 (156 to 162) | 27 (22 to 33) | 47 (43 to 53) | 115 (114 to 117) | 338,331 (327,984 to 343,824) | 71 (57 to 82) | 0 (0 to 0) | 3.32 (2.53 to 3.96) | 67.6% (65.5% to 69.6%) | – | – |
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 49.9% (48.3% to 52.9%) | 136,571 (121,584 to 145,136) | 16.5 (16.5 to 16.5) / 16.7 (14.8 to 17.7) |
| Pin + reorder + offload (T = 1) | 192 (192 to 192) | 0 (0 to 0) | 94 (91 to 98) | 185 (183 to 187) | 4 (2 to 5) | 3 (3 to 4) | 202,080 (194,464 to 208,720) | 26 (21 to 31) | 0 (0 to 0) | 2.02 (1.70 to 2.19) | 57.8% (56.7% to 58.8%) | 97,013 (91,936 to 102,656) | 16.5 (16.5 to 16.5) / 11.9 (11.2 to 12.6) |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive | 0 | 6 | 0 | 0 | 0 | 22 | 0 | 508 | 40 | 3.89, 3.87, 3.96 |
| Adaptive + reorder | 0 | 9 | 0 | 0 | 0 | 19 | 0 | 539 | 9 | 3.96, 3.86, 3.88 |

### Exponential pauses, A = 12

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 7.4% (5.3% to 8.9%) | 489,218 (481,444 to 500,653) | 2.44 (2.23 to 2.56) | 9.0 (6.0 to 14.0) | 2,264 (2,143 to 2,345) | 4,916 (4,685 to 5,047) | 33.74 (33.37 to 34.17) | 45.24 (44.36 to 46.60) | 0.332 (0.328 to 0.337) |
| Fixed T = 2 + reorder | +49.9 pp (+47.2 pp to +51.7 pp) | -263,881 (-273,053 to -249,238) | +0.97 (+0.88 to +1.06) | -6.0 (-8.0 to -4.0) | -239 (-279 to -174) | +14,169 (+10,748 to +16,049) | -8.99 (-9.38 to -8.22) | -8.09 (-9.45 to -6.51) | +0.109 (+0.093 to +0.125) |
| Best fixed + reorder (T = 0.5) | +27.3 pp (+26.1 pp to +28.1 pp) | -144,531 (-148,645 to -138,126) | +0.45 (+0.42 to +0.50) | -5.7 (-11.0 to -3.0) | -103 (-142 to -76) | +12,122 (+8,596 to +16,486) | -5.14 (-5.54 to -4.83) | -5.29 (-5.75 to -4.90) | +0.053 (+0.046 to +0.059) |
| Adaptive | +10.5 pp (+5.3 pp to +14.7 pp) | -55,599 (-77,754 to -27,984) | +0.48 (+0.39 to +0.66) | -4.0 (-8.0 to -1.0) | +124 (+69 to +169) | +319 (+113 to +629) | -1.64 (-2.47 to -0.58) | -0.07 (-0.96 to +1.10) | +0.020 (+0.010 to +0.029) |
| Adaptive + reorder | +18.2 pp (+15.6 pp to +20.4 pp) | -96,407 (-107,834 to -82,656) | +0.36 (+0.24 to +0.45) | -3.7 (-9.0 to 0.0) | -62 (-110 to -19) | +15,034 (+10,092 to +20,079) | -3.13 (-3.55 to -2.78) | -1.70 (-3.03 to +0.17) | +0.030 (+0.025 to +0.038) |
| Adaptive + reorder, max-wait 5 s | +19.0 pp (+16.8 pp to +22.7 pp) | -100,492 (-119,958 to -88,944) | +0.32 (+0.14 to +0.53) | -4.0 (-10.0 to +1.0) | -131 (-218 to -52) | +1,596 (+1,534 to +1,651) | -3.37 (-3.94 to -2.96) | -3.32 (-3.54 to -3.02) | +0.036 (+0.026 to +0.045) |
| Stock + offload | +67.1 pp (+65.7 pp to +69.3 pp) | -354,730 (-366,022 to -347,059) | -0.97 (-1.03 to -0.92) | -2.3 (-8.0 to +2.0) | -1,510 (-1,561 to -1,431) | -686 (-816 to -453) | -15.51 (-16.11 to -14.94) | -19.20 (-19.54 to -18.58) | +0.268 (+0.237 to +0.295) |
| Pin + reorder + offload (T = 0.5) | +67.8 pp (+66.4 pp to +69.7 pp) | -358,041 (-368,284 to -351,061) | -0.18 (-0.23 to -0.12) | -6.3 (-11.0 to -3.0) | -1,217 (-1,270 to -1,149) | +1,127 (+613 to +1,457) | -14.66 (-15.20 to -14.12) | -18.39 (-18.92 to -17.80) | +0.237 (+0.197 to +0.264) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 7.4% (5.3% to 8.9%) | – | – |
| Fixed T = 2 + reorder | 192 (192 to 192) | 0 (0 to 0) | 131 (127 to 134) | 123 (114 to 137) | 34 (28 to 37) | 35 (27 to 41) | 280,629 (272,464 to 285,296) | 164 (159 to 167) | 0 (0 to 0) | 18.39 (15.34 to 20.06) | 57.4% (56.1% to 59.8%) | – | – |
| Best fixed + reorder (T = 0.5) | 192 (192 to 192) | 0 (0 to 0) | 58 (52 to 65) | 184 (183 to 184) | 8 (8 to 9) | 0 (0 to 0) | 127,408 (119,456 to 136,032) | 148 (143 to 152) | 0 (0 to 0) | 16.27 (12.53 to 20.74) | 34.8% (33.4% to 36.7%) | – | – |
| Adaptive | 53 (48 to 57) | 139 (135 to 144) | 41 (30 to 49) | 28 (21 to 35) | 11 (7 to 17) | 14 (10 to 21) | 86,528 (65,248 to 97,760) | 0 (0 to 0) | 0 (0 to 0) | 4.61 (4.39 to 4.74) | 17.9% (14.2% to 20.0%) | – | – |
| Adaptive + reorder | 73 (69 to 81) | 119 (111 to 123) | 53 (45 to 57) | 35 (31 to 40) | 9 (6 to 11) | 29 (24 to 35) | 107,915 (95,808 to 117,840) | 173 (164 to 179) | 0 (0 to 0) | 19.04 (14.40 to 23.87) | 25.7% (23.8% to 27.6%) | – | – |
| Adaptive + reorder, max-wait 5 s | 73 (70 to 77) | 119 (115 to 122) | 56 (53 to 59) | 26 (24 to 28) | 17 (10 to 24) | 30 (25 to 35) | 119,733 (114,288 to 127,712) | 155 (142 to 165) | 30 (23 to 35) | 6.01 (5.79 to 6.16) | 26.4% (25.6% to 28.0%) | – | – |
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 14.5% (14.2% to 14.8%) | 317,600 (315,680 to 319,056) | 16.5 (16.5 to 16.5) / 39.1 (38.7 to 39.4) |
| Pin + reorder + offload (T = 0.5) | 192 (192 to 192) | 0 (0 to 0) | 53 (49 to 57) | 182 (180 to 186) | 10 (6 to 12) | 0 (0 to 0) | 113,653 (109,360 to 117,536) | 112 (102 to 123) | 0 (0 to 0) | 5.74 (5.36 to 6.14) | 31.2% (26.8% to 34.6%) | 232,453 (215,200 to 254,304) | 16.5 (16.5 to 16.5) / 28.7 (26.8 to 31.4) |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive | 11 | 10 | 1 | 0 | 0 | 47 | 0 | 91 | 416 | 3.18, 3.16, 3.16 |
| Adaptive + reorder | 22 | 18 | 0 | 0 | 0 | 68 | 0 | 112 | 356 | 2.56, 3.12, 3.13 |
| Adaptive + reorder, max-wait 5 s | 5 | 32 | 0 | 0 | 0 | 13 | 0 | 169 | 357 | 3.06, 3.69, 3.28 |

### Exponential pauses, A = 16

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 5.7% (4.0% to 7.2%) | 498,367 (490,322 to 507,525) | 5.79 (5.52 to 5.97) | 6.7 (5.0 to 9.0) | 4,310 (4,265 to 4,341) | 7,674 (7,283 to 7,978) | 44.38 (44.05 to 44.55) | 58.21 (57.53 to 59.24) | 0.331 (0.323 to 0.336) |
| Fixed T = 2 + reorder | +53.1 pp (+52.9 pp to +53.3 pp) | -280,690 (-281,590 to -279,440) | +0.82 (+0.73 to +0.93) | -5.0 (-9.0 to -2.0) | -865 (-902 to -845) | +18,479 (+16,697 to +20,152) | -12.62 (-12.85 to -12.18) | -13.46 (-16.79 to -9.37) | +0.110 (+0.100 to +0.120) |
| Best fixed + reorder (T = 0.5) | +27.1 pp (+26.5 pp to +28.3 pp) | -143,242 (-149,301 to -140,126) | +0.15 (+0.04 to +0.24) | -2.7 (-6.0 to +2.0) | -556 (-612 to -490) | +21,366 (+19,359 to +24,631) | -7.46 (-8.01 to -7.15) | -6.57 (-8.97 to -3.90) | +0.054 (+0.049 to +0.058) |
| Adaptive | +2.7 pp (+1.5 pp to +3.7 pp) | -14,105 (-19,465 to -7,949) | +0.08 (+0.03 to +0.16) | -2.7 (-4.0 to -1.0) | +11 (-49 to +63) | -137 (-509 to +104) | -0.46 (-0.71 to -0.31) | +0.23 (-1.00 to +0.95) | +0.002 (+0.001 to +0.004) |
| Adaptive + reorder | +10.2 pp (+8.8 pp to +11.8 pp) | -53,671 (-62,236 to -46,710) | -0.29 (-0.38 to -0.16) | -1.3 (-2.0 to 0.0) | -351 (-400 to -272) | +30,311 (+27,793 to +32,745) | -2.98 (-3.38 to -2.75) | +2.52 (-1.32 to +4.45) | +0.013 (+0.006 to +0.021) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 5.7% (4.0% to 7.2%) | – | – |
| Fixed T = 2 + reorder | 192 (192 to 192) | 0 (0 to 0) | 137 (136 to 137) | 130 (127 to 136) | 26 (25 to 29) | 36 (31 to 40) | 290,475 (288,128 to 292,896) | 173 (169 to 179) | 0 (0 to 0) | 25.30 (23.91 to 26.48) | 58.8% (57.1% to 60.5%) | – | – |
| Best fixed + reorder (T = 0.5) | 192 (192 to 192) | 0 (0 to 0) | 60 (58 to 62) | 184 (182 to 186) | 8 (6 to 10) | 0 (0 to 0) | 131,109 (128,464 to 132,768) | 172 (169 to 175) | 0 (0 to 0) | 28.01 (25.87 to 31.91) | 32.8% (30.5% to 34.2%) | – | – |
| Adaptive | 20 (14 to 27) | 172 (165 to 178) | 15 (12 to 18) | 7 (4 to 13) | 1 (1 to 2) | 11 (8 to 13) | 36,709 (29,184 to 41,952) | 0 (0 to 0) | 0 (0 to 0) | 6.87 (6.63 to 7.28) | 8.4% (6.8% to 9.6%) | – | – |
| Adaptive + reorder | 30 (27 to 34) | 162 (158 to 165) | 24 (19 to 31) | 7 (3 to 12) | 6 (1 to 10) | 17 (12 to 24) | 53,008 (41,808 to 70,112) | 179 (176 to 184) | 0 (0 to 0) | 36.88 (34.66 to 39.33) | 15.9% (13.8% to 19.0%) | – | – |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive | 0 | 11 | 1 | 0 | 0 | 0 | 4 | 44 | 516 | 4.00, 3.54, 2.66 |
| Adaptive + reorder | 0 | 8 | 0 | 0 | 0 | 20 | 0 | 61 | 487 | 3.90, 3.27, 3.09 |

### Mix pauses, A = 8

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 59.5% (53.8% to 64.5%) | 214,063 (187,506 to 243,905) | 0.15 (0.09 to 0.19) | 1.0 (0.0 to 2.0) | 373 (306 to 424) | 2,350 (2,323 to 2,400) | 16.30 (15.94 to 16.83) | 29.24 (27.31 to 32.40) | 0.458 (0.446 to 0.467) |
| Best fixed + reorder (T = 1) | +6.7 pp (+3.3 pp to +9.0 pp) | -35,440 (-47,611 to -17,181) | +0.06 (+0.04 to +0.10) | -0.3 (-1.0 to 0.0) | 0 (-17 to +12) | +822 (+148 to +1,262) | -0.89 (-1.18 to -0.43) | -0.67 (-1.57 to -0.07) | +0.022 (+0.009 to +0.032) |
| Adaptive + reorder | +8.8 pp (+4.9 pp to +14.4 pp) | -46,434 (-75,960 to -26,097) | +0.15 (+0.06 to +0.27) | -0.7 (-1.0 to 0.0) | +42 (+28 to +61) | +585 (+71 to +1,266) | -1.05 (-1.86 to -0.47) | -0.03 (-0.44 to +0.41) | +0.031 (+0.013 to +0.056) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 59.5% (53.8% to 64.5%) | – | – |
| Best fixed + reorder (T = 1) | 192 (192 to 192) | 0 (0 to 0) | 144 (139 to 150) | 182 (177 to 184) | 4 (1 to 8) | 6 (5 to 7) | 306,933 (297,056 to 318,720) | 33 (20 to 41) | 0 (0 to 0) | 2.48 (1.99 to 2.73) | 66.2% (62.9% to 68.0%) | – | – |
| Adaptive + reorder | 192 (192 to 192) | 0 (0 to 0) | 166 (164 to 167) | 37 (31 to 41) | 21 (17 to 26) | 133 (125 to 144) | 352,192 (348,960 to 355,968) | 47 (27 to 57) | 0 (0 to 0) | 2.20 (1.54 to 2.69) | 68.3% (67.2% to 69.5%) | – | – |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive + reorder | 0 | 27 | 35 | 0 | 3 | 17 | 0 | 494 | 0 | 3.46, 3.58, 3.85 |

### Mix pauses, A = 12

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 11.7% (9.2% to 16.7%) | 466,619 (440,409 to 479,911) | 2.43 (1.96 to 2.71) | 7.0 (3.0 to 12.0) | 2,218 (1,911 to 2,378) | 5,215 (5,114 to 5,377) | 32.69 (31.48 to 33.38) | 48.67 (47.60 to 49.59) | 0.342 (0.340 to 0.345) |
| Best fixed + reorder (T = 0.5) | +40.9 pp (+35.5 pp to +46.2 pp) | -215,889 (-244,120 to -187,588) | -0.07 (-0.19 to -0.01) | -1.3 (-10.0 to +5.0) | -678 (-787 to -505) | +8,484 (+5,519 to +13,313) | -9.05 (-10.28 to -7.78) | -9.24 (-12.15 to -5.14) | +0.108 (+0.096 to +0.119) |
| Adaptive + reorder | +42.3 pp (+39.8 pp to +46.1 pp) | -223,705 (-243,874 to -210,499) | +0.03 (-0.01 to +0.10) | -4.0 (-9.0 to 0.0) | -660 (-750 to -567) | +9,520 (+3,407 to +14,457) | -9.34 (-10.31 to -8.59) | -11.54 (-12.29 to -10.81) | +0.115 (+0.104 to +0.127) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | CPU hit tokens | Offload stored / loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 11.7% (9.2% to 16.7%) | – | – |
| Best fixed + reorder (T = 0.5) | 192 (192 to 192) | 0 (0 to 0) | 116 (111 to 126) | 178 (174 to 182) | 14 (10 to 18) | 0 (0 to 0) | 248,389 (237,408 to 269,568) | 144 (131 to 152) | 0 (0 to 0) | 13.08 (9.82 to 18.24) | 52.6% (50.1% to 55.4%) | – | – |
| Adaptive + reorder | 191 (190 to 191) | 1 (1 to 2) | 126 (115 to 133) | 142 (129 to 161) | 24 (15 to 30) | 25 (14 to 35) | 268,336 (245,536 to 284,176) | 167 (164 to 169) | 0 (0 to 0) | 14.24 (8.19 to 19.12) | 54.0% (50.3% to 56.5%) | – | – |

Chosen-T histogram (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| Config | ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Adaptive + reorder | 93 | 322 | 51 | 0 | 12 | 6 | 4 | 84 | 4 | 1.30, 0.86, 1.50 |

## Plots

Mean over pause seeds 1–3, bars show min–max. "Best fixed + reorder" is T = 4, 1, 0.5, 0.5 at
A = 6, 8, 12, 16 (T = 1 at A = 8 and 0.5 at A = 12 with offload).

Exponential pauses:

![Throughput vs agents, exponential pauses](overnight-1-exp-throughput.png)

![Prefix-cache hit rate vs agents, exponential pauses](overnight-1-exp-hit-rate.png)

![Waiting requests, mean, vs agents, exponential pauses](overnight-1-exp-waiting-mean.png)

CPU offload (exponential pauses):

![Throughput vs agents, offload](overnight-1-offload-throughput.png)

![Prefix-cache hit rate vs agents, offload](overnight-1-offload-hit-rate.png)

![Waiting requests, mean, vs agents, offload](overnight-1-offload-waiting-mean.png)

Mix pauses:

![Throughput vs agents, mix pauses](overnight-1-mix-throughput.png)

![Prefix-cache hit rate vs agents, mix pauses](overnight-1-mix-hit-rate.png)

![Waiting requests, mean, vs agents, mix pauses](overnight-1-mix-waiting-mean.png)

Generated with (`BEST` labels the three `ttl{4,1,0.5}-reorder` configs "Best fixed + reorder"):

```
BEST=(--label "llama8b-awq-1024-ttl4-reorder=Best fixed + reorder"
      --label "llama8b-awq-1024-ttl1-reorder=Best fixed + reorder"
      --label "llama8b-awq-1024-ttl0.5-reorder=Best fixed + reorder")
python -m kvlease.bench.plots --out docs/runs/overnight-1-exp \
  --note "exponential pauses, workload seed 1, pause seeds 1–3" \
  --label llama8b-awq-1024=Stock --label "llama8b-awq-1024-ttl2-reorder=Fixed T = 2 + reorder" "${BEST[@]}" \
  --label llama8b-awq-1024-adaptive=Adaptive --label "llama8b-awq-1024-adaptive-reorder=Adaptive + reorder" \
  --label "llama8b-awq-1024-adaptive-reorder-mw5=Adaptive + reorder, max-wait 5 s" \
  results/ov-stock-exp-*.jsonl results/ov-c2s-exp-*.jsonl results/ov-best-t4-exp-*.jsonl \
  results/ov-best-t1-exp-*.jsonl results/ov-best-t0.5-exp-*.jsonl results/ov-adaptive-exp-*.jsonl \
  results/ov-adaptive-r-exp-*.jsonl results/ov-adaptive-r-mw5-exp-*.jsonl
python -m kvlease.bench.plots --out docs/runs/overnight-1-offload \
  --note "exponential pauses, workload seed 1, pause seeds 1–3" \
  --label llama8b-awq-1024=Stock "${BEST[@]}" --label "llama8b-awq-1024-offload20=Stock + offload" \
  --label "llama8b-awq-1024-ttl1-reorder-offload20=Pin + reorder + offload" \
  --label "llama8b-awq-1024-ttl0.5-reorder-offload20=Pin + reorder + offload" \
  results/ov-stock-exp-a8-*.jsonl results/ov-stock-exp-a12-*.jsonl results/ov-best-t1-exp-*.jsonl \
  results/ov-best-t0.5-exp-a12-*.jsonl results/ov-stock-off-exp-*.jsonl \
  results/ov-best-t1-off-exp-*.jsonl results/ov-best-t0.5-off-exp-*.jsonl
python -m kvlease.bench.plots --out docs/runs/overnight-1-mix \
  --note "mix pauses, workload seed 1, pause seeds 1–3" \
  --label llama8b-awq-1024=Stock "${BEST[@]}" --label "llama8b-awq-1024-adaptive-reorder=Adaptive + reorder" \
  results/ov-stock-mix-*.jsonl results/ov-best-t1-mix-*.jsonl results/ov-best-t0.5-mix-*.jsonl \
  results/ov-adaptive-r-mix-*.jsonl
```

## Files

Results on the lab: `results/ov-{config}-{exp|mix}-a{A}-p{P}.jsonl` with config in stock, c2s
(fixed T = 2 + reorder), best-t4, best-t1, best-t0.5, stock-off, best-t1-off, best-t0.5-off,
adaptive, adaptive-r, adaptive-r-mw5; warm-ups in `results/ov-{config}-warmup-{HHMMSS}.jsonl`.
Each file's run record holds the workload, generator settings (pause seed and distribution),
filler seed and the `/metrics` before/after diff.
