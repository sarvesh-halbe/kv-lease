# Offload at high load: A = 16 and 24, CPU offload 20 GiB

Date: 2026-12-21, 11:39 to 12:35

Four configs at A = 16 and A = 24, exponential pauses, each run once per pause seed 1, 2 and 3:
24 runs. Every config is paired with stock at the same A and pause seed, and the two pin configs
also with stock + offload. Numbers only. Earlier offload runs: `overnight-1.md` (A = 8, 12),
`offload-pressure.md` (A = 12, 2–16 GiB).

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-adaptive` at `139152b`, in `~/kvlease-ttl-env` (fixed T here) |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 5 server starts |
| Workload | closed loop, `--agents A --workload-seed 1 --pause-seed P`: 48 jobs, 240 turns, 192 pinnable turns; exponential pauses, mean 1.47 s; fresh filler seed per run |
| kv-lease | branch `ttl-pin` at `a8a4824` |
| Script | `results/sweep-offload-highload.sh` on the lab, log `results/sweep-offload-highload.out` |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock | `llama8b-awq-1024.json` | none (stock vLLM) |
| Stock + offload | `llama8b-awq-1024-offload20.json` | stock vLLM with `--kv-offloading-size 20` |
| Pin + reorder + offload (T = 2) | `llama8b-awq-1024-ttl2-reorder-mw5-offload20.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |
| Pin + reorder + offload (T = 4) | `llama8b-awq-1024-ttl4-reorder-mw5-offload20.json` | `--kv-pin-ttl 4.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |

Order: stock, stock + offload, pin + reorder + offload T = 2, then T = 4. For each config: start
the server, do one A = 8 warm-up run with the default pauses (not measured), then pause seed 1, 2,
3, with A = 16 and 24 inside each seed. Stock was rerun here (not reused from overnight-1). The
prefix cache and its CPU copy are reset before every run. The script checked that no other
process was on the GPU before each start and started the stock server again at the end
(12:35:25).

Every run, warm-ups included: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%.
Prefill computed equals prefix-cache queries minus GPU hits minus CPU hits from `/metrics`. In
every pin run, pins created is 192 and equals the sum of the three release counts.

Hit rate is GPU + CPU (`total_hit_rate`) for offload configs and GPU only for stock; the counters
tables give both. Waiting mean and peak come from the ~1 s samples of
`vllm:num_requests_waiting`. Longest TTFT is client side (request sent to first token). Longest
queue wait is the fork's `vllm:kv_queue_wait_max_seconds`. Aged counts requests moved to the
front by `--kv-reorder-max-wait`.

In the paired tables, the first row is mean (min to max) over pause seeds 1–3, and every other
row is the mean paired difference from that first row's config at the same A and pause seed
(min to max).

## Results

### A = 16

Paired difference vs stock:

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 5.5% (4.0% to 6.8%) | 499,567 (492,335 to 507,528) | 5.75 (5.47 to 5.94) | 6.3 (2.0 to 9.0) | 4,295 (4,228 to 4,340) | 7,678 (7,281 to 7,979) | 44.38 (44.03 to 44.56) | 57.91 (57.53 to 58.37) | 0.332 (0.323 to 0.338) |
| Stock + offload | +68.9 pp (+67.5 pp to +70.3 pp) | -363,866 (-371,651 to -356,685) | -1.43 (-1.73 to -1.21) | -1.0 (-5.0 to +2.0) | -2,609 (-2,635 to -2,574) | -2,237 (-2,537 to -1,841) | -21.19 (-21.52 to -20.99) | -25.68 (-26.43 to -25.25) | +0.279 (+0.255 to +0.296) |
| Pin + reorder + offload (T = 2) | +70.1 pp (+68.7 pp to +71.5 pp) | -370,267 (-378,023 to -363,144) | +2.04 (+1.75 to +2.29) | -3.3 (-6.0 to 0.0) | -716 (-730 to -703) | +2,197 (+1,950 to +2,618) | -13.82 (-13.99 to -13.71) | -13.75 (-15.21 to -12.46) | +0.133 (+0.124 to +0.141) |
| Pin + reorder + offload (T = 4) | +69.8 pp (+68.5 pp to +71.3 pp) | -368,936 (-376,926 to -361,899) | +2.70 (+2.46 to +2.95) | -4.7 (-8.0 to 0.0) | -240 (-301 to -179) | +4,501 (+3,174 to +5,193) | -11.82 (-12.52 to -11.27) | -12.60 (-14.89 to -11.01) | +0.116 (+0.098 to +0.130) |

Paired difference vs stock + offload:

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload, mean (min to max) | 74.3% (74.3% to 74.3%) | 135,701 (135,577 to 135,877) | 4.33 (3.75 to 4.72) | 5.3 (2.0 to 11.0) | 1,686 (1,609 to 1,743) | 5,441 (5,440 to 5,442) | 23.18 (23.01 to 23.49) | 32.23 (31.94 to 32.58) | 0.611 (0.577 to 0.631) |
| Pin + reorder + offload (T = 2) | +1.2 pp (+1.2 pp to +1.2 pp) | -6,401 (-6,459 to -6,372) | +3.47 (+3.41 to +3.50) | -2.3 (-6.0 to 0.0) | +1,893 (+1,860 to +1,932) | +4,435 (+3,866 to +5,155) | +7.37 (+7.08 to +7.81) | +11.93 (+10.04 to +12.90) | -0.146 (-0.155 to -0.131) |
| Pin + reorder + offload (T = 4) | +1.0 pp (+0.9 pp to +1.0 pp) | -5,070 (-5,275 to -4,721) | +4.13 (+3.91 to +4.29) | -3.7 (-10.0 to 0.0) | +2,370 (+2,334 to +2,441) | +6,738 (+5,508 to +7,673) | +9.38 (+9.00 to +9.81) | +13.07 (+10.46 to +15.42) | -0.163 (-0.167 to -0.156) |

Waiting requests (`vllm:num_requests_waiting`, ~1 s samples), mean over pause seeds 1–3 (min to max):

| Config | Waiting mean | Waiting peak | Longest queue wait (s) |
|---|---|---|---|
| Stock | 5.75 (5.47 to 5.94) | 12.0 (12.0 to 12.0) | – |
| Stock + offload | 4.33 (3.75 to 4.72) | 12.0 (12.0 to 12.0) | – |
| Pin + reorder + offload (T = 2) | 7.79 (7.22 to 8.23) | 14.3 (14.0 to 15.0) | 9.39 (8.98 to 10.17) |
| Pin + reorder + offload (T = 4) | 8.45 (7.93 to 8.80) | 14.0 (14.0 to 14.0) | 11.63 (10.54 to 12.50) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored (GiB) | Loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | 5.5% (4.0% to 6.8%) | – | – | – | – |
| Stock + offload | – | – | – | – | – | – | – | – | 7.2% (6.1% to 8.0%) | 74.3% (74.3% to 74.3%) | 354,651 (350,496 to 360,304) | 16.47 (16.47 to 16.47) | 43.49 (43.03 to 44.22) |
| Pin + reorder + offload (T = 2) | 192 (192 to 192) | 86 (82 to 90) | 83 (81 to 86) | 84 (78 to 89) | 25 (22 to 28) | 184,453 (178,768 to 190,640) | 138 (129 to 151) | 106 (93 to 114) | 38.4% (37.4% to 39.2%) | 75.5% (75.5% to 75.6%) | 196,101 (192,352 to 201,552) | 16.47 (16.47 to 16.47) | 24.69 (24.11 to 25.72) |
| Pin + reorder + offload (T = 4) | 192 (192 to 192) | 76 (74 to 78) | 10 (8 to 11) | 128 (120 to 133) | 54 (48 to 64) | 166,203 (161,616 to 169,728) | 123 (117 to 130) | 125 (123 to 126) | 33.4% (32.6% to 34.4%) | 75.3% (75.2% to 75.3%) | 221,136 (216,192 to 225,168) | 16.47 (16.47 to 16.47) | 27.50 (26.63 to 28.00) |

### A = 24

Paired difference vs stock:

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 2.2% (2.0% to 2.5%) | 517,053 (515,369 to 517,897) | 12.47 (12.16 to 12.74) | 7.0 (3.0 to 13.0) | 8,458 (8,311 to 8,599) | 13,421 (12,987 to 13,788) | 65.72 (65.51 to 65.97) | 86.17 (85.47 to 87.24) | 0.327 (0.326 to 0.328) |
| Stock + offload | +72.0 pp (+71.7 pp to +72.2 pp) | -380,522 (-381,332 to -378,981) | -1.72 (-2.22 to -1.43) | +2.7 (-3.0 to +8.0) | -4,694 (-4,755 to -4,649) | -4,430 (-4,795 to -3,992) | -31.88 (-32.06 to -31.63) | -42.42 (-44.60 to -40.88) | +0.297 (+0.273 to +0.312) |
| Pin + reorder + offload (T = 2) | +72.3 pp (+72.0 pp to +72.5 pp) | -382,111 (-383,099 to -380,632) | +2.49 (+1.87 to +2.84) | -3.0 (-9.0 to +1.0) | -1,450 (-1,569 to -1,330) | +12,606 (+10,527 to +15,397) | -18.13 (-18.61 to -17.72) | -24.49 (-29.08 to -19.36) | +0.116 (+0.108 to +0.125) |
| Pin + reorder + offload (T = 4) | +72.3 pp (+71.9 pp to +72.5 pp) | -381,961 (-382,884 to -380,119) | +2.61 (+2.42 to +2.77) | -3.7 (-7.0 to 0.0) | -1,070 (-1,329 to -711) | +15,867 (+12,982 to +17,374) | -16.41 (-17.41 to -15.02) | -23.08 (-27.04 to -19.39) | +0.100 (+0.079 to +0.112) |

Paired difference vs stock + offload:

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload, mean (min to max) | 74.2% (74.1% to 74.2%) | 136,530 (136,388 to 136,643) | 10.75 (9.94 to 11.31) | 9.7 (8.0 to 11.0) | 3,764 (3,662 to 3,844) | 8,991 (8,987 to 8,994) | 33.84 (33.57 to 34.04) | 43.74 (42.65 to 44.90) | 0.624 (0.598 to 0.640) |
| Pin + reorder + offload (T = 2) | +0.3 pp (+0.3 pp to +0.3 pp) | -1,589 (-1,767 to -1,348) | +4.21 (+4.09 to +4.28) | -5.7 (-7.0 to -4.0) | +3,244 (+3,080 to +3,348) | +17,036 (+15,029 to +20,192) | +13.75 (+13.02 to +14.22) | +17.93 (+15.52 to +22.43) | -0.181 (-0.192 to -0.165) |
| Pin + reorder + offload (T = 4) | +0.3 pp (+0.2 pp to +0.3 pp) | -1,439 (-1,630 to -1,138) | +4.34 (+4.17 to +4.64) | -6.3 (-8.0 to -4.0) | +3,624 (+3,349 to +3,938) | +20,297 (+16,975 to +22,169) | +15.47 (+14.53 to +16.61) | +19.34 (+14.74 to +21.78) | -0.198 (-0.204 to -0.193) |

Waiting requests (`vllm:num_requests_waiting`, ~1 s samples), mean over pause seeds 1–3 (min to max):

| Config | Waiting mean | Waiting peak | Longest queue wait (s) |
|---|---|---|---|
| Stock | 12.47 (12.16 to 12.74) | 20.0 (20.0 to 20.0) | – |
| Stock + offload | 10.75 (9.94 to 11.31) | 20.0 (20.0 to 20.0) | – |
| Pin + reorder + offload (T = 2) | 14.96 (14.03 to 15.58) | 22.3 (22.0 to 23.0) | 25.40 (23.10 to 28.63) |
| Pin + reorder + offload (T = 4) | 15.08 (14.58 to 15.51) | 22.0 (22.0 to 22.0) | 28.85 (25.62 to 30.75) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored (GiB) | Loaded (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | 2.2% (2.0% to 2.5%) | – | – | – | – |
| Stock + offload | – | – | – | – | – | – | – | – | 2.6% (2.0% to 3.4%) | 74.2% (74.1% to 74.2%) | 378,037 (374,064 to 381,248) | 16.47 (16.47 to 16.47) | 46.43 (45.77 to 46.82) |
| Pin + reorder + offload (T = 2) | 192 (192 to 192) | 22 (19 to 24) | 32 (29 to 36) | 148 (147 to 150) | 11 (8 to 16) | 51,627 (43,216 to 55,952) | 158 (150 to 172) | 198 (196 to 202) | 12.1% (9.5% to 14.1%) | 74.5% (74.4% to 74.5%) | 329,424 (319,168 to 343,088) | 16.47 (16.47 to 16.47) | 41.29 (40.09 to 42.90) |
| Pin + reorder + offload (T = 4) | 192 (192 to 192) | 21 (18 to 23) | 5 (3 to 7) | 171 (169 to 174) | 16 (11 to 20) | 47,669 (42,240 to 53,296) | 160 (145 to 175) | 198 (194 to 201) | 11.0% (9.8% to 11.6%) | 74.4% (74.4% to 74.5%) | 335,440 (332,176 to 341,424) | 16.47 (16.47 to 16.47) | 41.82 (41.41 to 42.05) |

## Plots

Mean over pause seeds 1–3, bars show min–max.

![Throughput vs agents](offload-highload-throughput.png)

![Prefix-cache hit rate vs agents](offload-highload-hit-rate.png)

![Waiting requests, mean, vs agents](offload-highload-waiting-mean.png)

Generated with:

```
python -m kvlease.bench.plots --out docs/runs/offload-highload \
  --note "offload 20 GiB, exponential pauses, workload seed 1, pause seeds 1–3" \
  --label llama8b-awq-1024=Stock --label "llama8b-awq-1024-offload20=Stock + offload" \
  --label "llama8b-awq-1024-ttl2-reorder-mw5-offload20=Pin + reorder + offload (T = 2)" \
  --label "llama8b-awq-1024-ttl4-reorder-mw5-offload20=Pin + reorder + offload (T = 4)" \
  results/oh-stock-a*-p*.jsonl results/oh-stock-off-a*-p*.jsonl results/oh-pin2-off-a*-p*.jsonl \
  results/oh-pin4-off-a*-p*.jsonl
```

## Files

Results on the lab: `results/oh-{config}-a{A}-p{P}.jsonl` with config in stock, stock-off,
pin2-off, pin4-off; warm-ups in `results/oh-{config}-warmup.jsonl`. Each file's run record holds
the workload, generator settings, filler seed, server flags and the `/metrics` before/after diff.
