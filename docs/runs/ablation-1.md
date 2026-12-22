# Ablation 1: pin and queue reorder, separately and together

Date: 2026-12-20, 17:04 to 18:11

Four server configs at A = 8 (T = 1) and A = 12 (T = 0.5), each run once per pause seed 1, 2
and 3. Warm-up after every server start, prefix cache reset before every run. Numbers only.
Earlier sweeps: `m3-sweep-1.md` (stock), `ttl-sweep-1.md`, `ttl-sweep-2.md` (pin).

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env`, `configs/runs/llama8b-awq-1024.json` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-pin` at `d871657` (v0.31.0 plus the KV pin and `--kv-reorder`), in `~/kvlease-ttl-env` |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the fork flags below |
| KV cache | B = 1,024 blocks of 16 tokens at every start |
| Workload | closed loop, `--agents A --workload-seed 1 --pause-seed P`: 48 jobs, 240 turns, 192 pinnable turns; fresh filler seed per run |
| kv-lease | branch `ttl-pin` at `4fa1da8` |
| Script | `results/sweep-ablation.sh` on the lab, log `results/sweep-ablation.out` |

| Config | Run config | Fork flags |
|---|---|---|
| Stock | `llama8b-awq-1024.json` | none (stock vLLM) |
| Pin only (T = 1) | `llama8b-awq-1024-ttl1.json` | `--kv-pin-ttl 1.0` |
| Pin only (T = 0.5) | `llama8b-awq-1024-ttl0.5.json` | `--kv-pin-ttl 0.5` |
| Reorder only | `llama8b-awq-1024-ttl0-reorder.json` | `--kv-pin-ttl 0.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Pin + reorder (T = 1) | `llama8b-awq-1024-ttl1-reorder.json` | `--kv-pin-ttl 1.0 --kv-reorder --kv-reorder-max-wait 0.0` |
| Pin + reorder (T = 0.5) | `llama8b-awq-1024-ttl0.5-reorder.json` | `--kv-pin-ttl 0.5 --kv-reorder --kv-reorder-max-wait 0.0` |

Order: stock (A = 8 and 12), pin T = 1 (A = 8), pin + reorder T = 1 (A = 8), pin T = 0.5
(A = 12), pin + reorder T = 0.5 (A = 12), reorder only (A = 8 and 12). For each config: start the
server, do one A = 8 warm-up run with the default pauses (not measured), then pause seed 1, 2, 3,
looping over A inside each seed. The script checked that no other process was on the GPU before
each start, checked that fork servers export `vllm:kv_reorder_moved_total`, and started the stock
server again at the end.

Pause seed P redraws only the tool pauses (`random.Random("pause-P")`, same distribution and
mean); job sizes and turn counts are those of workload seed 1. The same pause seed gives the same
pauses in every config, so each fork run is paired with the stock run of the same A and P.

Every run, warm-ups included: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%.
Prefill computed (prompt tokens minus cached tokens) equals prefix-cache queries minus hits from
`/metrics`, and pins created equals the sum of the three release counts.

Longest TTFT is client side (request sent to first token), so it includes queue wait; it is
measured the same way for all four configs. Longest queue wait is the fork's
`vllm:kv_queue_wait_max_seconds` (waiting-queue time, including requests still waiting), so it
exists only for fork configs. Pinned / unpinned hit tokens: `vllm:kv_pin_hit_tokens_total` counts
the prefix-cache hit tokens in blocks a pin holds; unpinned is the run's hits minus that. Aged
counts requests moved to the front by `--kv-reorder-max-wait`, which is off (0) here.

In the tables, values in parentheses are the difference from stock at the same A and pause seed.

## Results

### A = 8, T = 1

**Pause seed 1**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 48.5% | 272,047 | 0.10 | 2 | 454 | 2,323 | 18.03 | 27.16 | 0.422 |
| Pin only (T = 1) | 58.9% (+10.4 pp) | 217,140 (-54,907) | 0.51 (+0.41) | 1 (-1) | 653 (+199) | 3,017 (+694) | 17.02 (-1.01) | 26.53 (-0.62) | 0.444 (+0.022) |
| Reorder only | 47.2% (-1.3 pp) | 278,773 (+6,726) | 0.14 (+0.04) | 2 (0) | 485 (+31) | 2,350 (+27) | 18.22 (+0.19) | 27.17 (+0.01) | 0.419 (-0.003) |
| Pin + reorder (T = 1) | 59.6% (+11.1 pp) | 213,406 (-58,641) | 0.35 (+0.25) | 2 (0) | 483 (+29) | 2,934 (+611) | 16.41 (-1.62) | 24.16 (-3.00) | 0.461 (+0.039) |

**Pause seed 2**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 45.9% | 285,894 | 0.15 | 3 | 483 | 2,328 | 18.46 | 25.17 | 0.413 |
| Pin only (T = 1) | 55.1% (+9.2 pp) | 237,224 (-48,670) | 0.81 (+0.66) | 0 (-3) | 789 (+306) | 3,923 (+1,595) | 17.85 (-0.61) | 24.96 (-0.22) | 0.437 (+0.024) |
| Reorder only | 45.4% (-0.5 pp) | 288,326 (+2,432) | 0.17 (+0.03) | 2 (-1) | 528 (+45) | 2,327 (-1) | 18.52 (+0.06) | 26.15 (+0.97) | 0.414 (+0.001) |
| Pin + reorder (T = 1) | 55.4% (+9.5 pp) | 235,765 (-50,129) | 0.39 (+0.25) | 1 (-2) | 583 (+100) | 3,299 (+971) | 17.24 (-1.22) | 22.54 (-2.63) | 0.448 (+0.035) |

**Pause seed 3**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 50.2% | 263,305 | 0.06 | 1 | 399 | 2,327 | 18.32 | 26.33 | 0.395 |
| Pin only (T = 1) | 60.4% (+10.2 pp) | 209,268 (-54,037) | 0.45 (+0.39) | 1 (0) | 585 (+186) | 2,874 (+547) | 17.53 (-0.79) | 25.41 (-0.92) | 0.416 (+0.021) |
| Reorder only | 48.7% (-1.5 pp) | 271,284 (+7,979) | 0.09 (+0.03) | 1 (0) | 427 (+28) | 2,325 (-2) | 18.62 (+0.30) | 26.94 (+0.61) | 0.391 (-0.004) |
| Pin + reorder (T = 1) | 58.0% (+7.8 pp) | 221,947 (-41,358) | 0.23 (+0.18) | 1 (0) | 437 (+38) | 3,838 (+1,511) | 17.37 (-0.95) | 24.51 (-1.82) | 0.416 (+0.022) |

**Mean paired difference vs stock over pause seeds 1–3 (min–max)**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Pin only (T = 1) | +9.9 pp (+9.2 pp to +10.4 pp) | -52,538 (-54,907 to -48,670) | +0.49 (+0.39 to +0.66) | -1 (-3 to 0) | +230 (+186 to +306) | +945 (+547 to +1,595) | -0.80 (-1.01 to -0.61) | -0.59 (-0.92 to -0.22) | +0.022 (+0.021 to +0.024) |
| Reorder only | -1.1 pp (-1.5 pp to -0.5 pp) | +5,712 (+2,432 to +7,979) | +0.03 (+0.03 to +0.04) | 0 (-1 to 0) | +35 (+28 to +45) | +8 (-2 to +27) | +0.19 (+0.06 to +0.30) | +0.53 (+0.01 to +0.97) | -0.002 (-0.004 to +0.001) |
| Pin + reorder (T = 1) | +9.5 pp (+7.8 pp to +11.1 pp) | -50,043 (-58,641 to -41,358) | +0.22 (+0.18 to +0.25) | -1 (-2 to 0) | +56 (+29 to +100) | +1,031 (+611 to +1,511) | -1.27 (-1.62 to -0.95) | -2.48 (-3.00 to -1.82) | +0.032 (+0.022 to +0.039) |

**Fork counters** (pin release counts: expired, pressure, next turn)

| Config | Pause seed | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned / unpinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Pin only (T = 1) | 1 | 192 | 95 | 181 | 9 | 2 | 201,936 / 109,392 | 0 | 0 | 2.35 |
| Pin only (T = 1) | 2 | 192 | 89 | 184 | 6 | 2 | 190,832 / 100,416 | 0 | 0 | 3.05 |
| Pin only (T = 1) | 3 | 192 | 89 | 183 | 7 | 2 | 194,400 / 124,800 | 0 | 0 | 2.25 |
| Reorder only | 1 | 0 | 0 | 0 | 0 | 0 | 0 / 249,696 | 11 | 0 | 1.50 |
| Reorder only | 2 | 0 | 0 | 0 | 0 | 0 | 0 / 240,144 | 16 | 0 | 1.46 |
| Reorder only | 3 | 0 | 0 | 0 | 0 | 0 | 0 / 257,184 | 6 | 0 | 1.46 |
| Pin + reorder (T = 1) | 1 | 192 | 104 | 184 | 4 | 4 | 222,240 / 92,816 | 35 | 0 | 2.08 |
| Pin + reorder (T = 1) | 2 | 192 | 91 | 184 | 6 | 2 | 196,912 / 95,792 | 39 | 0 | 2.43 |
| Pin + reorder (T = 1) | 3 | 192 | 91 | 186 | 3 | 3 | 198,400 / 108,112 | 23 | 0 | 2.72 |

### A = 12, T = 0.5

**Pause seed 1**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 8.1% | 485,559 | 2.50 | 7 | 2,306 | 4,688 | 33.38 | 44.37 | 0.337 |
| Pin only (T = 0.5) | 29.0% (+20.9 pp) | 375,292 (-110,267) | 4.11 (+1.61) | 1 (-6) | 3,027 (+722) | 6,175 (+1,487) | 31.26 (-2.11) | 44.34 (-0.02) | 0.363 (+0.026) |
| Reorder only | 12.7% (+4.6 pp) | 461,300 (-24,259) | 2.44 (-0.06) | 6 (-1) | 2,148 (-158) | 13,857 (+9,169) | 32.42 (-0.95) | 43.85 (-0.52) | 0.349 (+0.012) |
| Pin + reorder (T = 0.5) | 34.3% (+26.1 pp) | 347,421 (-138,138) | 2.90 (+0.40) | 4 (-3) | 2,216 (-89) | 21,175 (+16,487) | 28.54 (-4.83) | 39.16 (-5.21) | 0.393 (+0.056) |

**Pause seed 2**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 7.8% | 487,177 | 2.54 | 6 | 2,333 | 5,418 | 33.72 | 45.95 | 0.337 |
| Pin only (T = 0.5) | 27.8% (+20.0 pp) | 381,395 (-105,782) | 4.17 (+1.63) | 3 (-3) | 3,145 (+812) | 7,164 (+1,746) | 31.90 (-1.82) | 40.79 (-5.17) | 0.353 (+0.017) |
| Reorder only | 13.4% (+5.6 pp) | 457,631 (-29,546) | 2.62 (+0.08) | 6 (0) | 2,221 (-112) | 17,078 (+11,660) | 32.67 (-1.05) | 42.94 (-3.01) | 0.350 (+0.014) |
| Pin + reorder (T = 0.5) | 34.0% (+26.2 pp) | 348,649 (-138,528) | 2.99 (+0.45) | 7 (+1) | 2,234 (-99) | 17,706 (+12,287) | 28.57 (-5.16) | 40.81 (-5.14) | 0.388 (+0.052) |

**Pause seed 3**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock | 9.3% | 479,414 | 2.22 | 14 | 2,139 | 5,015 | 33.63 | 46.62 | 0.328 |
| Pin only (T = 0.5) | 30.3% (+21.0 pp) | 368,433 (-110,981) | 3.85 (+1.63) | 5 (-9) | 2,895 (+756) | 7,630 (+2,616) | 31.70 (-1.93) | 45.39 (-1.23) | 0.352 (+0.024) |
| Reorder only | 13.0% (+3.7 pp) | 459,651 (-19,763) | 2.25 (+0.03) | 13 (-1) | 2,126 (-14) | 11,783 (+6,769) | 33.75 (+0.12) | 44.13 (-2.49) | 0.323 (-0.005) |
| Pin + reorder (T = 0.5) | 32.6% (+23.4 pp) | 355,926 (-123,488) | 2.69 (+0.47) | 3 (-11) | 2,179 (+40) | 18,997 (+13,983) | 29.44 (-4.19) | 40.85 (-5.77) | 0.363 (+0.035) |

**Mean paired difference vs stock over pause seeds 1–3 (min–max)**

| | Hit rate | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Pin only (T = 0.5) | +20.6 pp (+20.0 pp to +21.0 pp) | -109,010 (-110,981 to -105,782) | +1.62 (+1.61 to +1.63) | -6 (-9 to -3) | +763 (+722 to +812) | +1,950 (+1,487 to +2,616) | -1.95 (-2.11 to -1.82) | -2.14 (-5.17 to -0.02) | +0.022 (+0.017 to +0.026) |
| Reorder only | +4.6 pp (+3.7 pp to +5.6 pp) | -24,523 (-29,546 to -19,763) | +0.02 (-0.06 to +0.08) | -1 (-1 to 0) | -94 (-158 to -14) | +9,199 (+6,769 to +11,660) | -0.63 (-1.05 to +0.12) | -2.01 (-3.01 to -0.52) | +0.007 (-0.005 to +0.014) |
| Pin + reorder (T = 0.5) | +25.2 pp (+23.4 pp to +26.2 pp) | -133,385 (-138,528 to -123,488) | +0.44 (+0.40 to +0.47) | -4 (-11 to +1) | -49 (-99 to +40) | +14,252 (+12,287 to +16,487) | -4.73 (-5.16 to -4.19) | -5.37 (-5.77 to -5.14) | +0.048 (+0.035 to +0.056) |

**Fork counters** (pin release counts: expired, pressure, next turn)

| Config | Pause seed | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned / unpinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Pin only (T = 0.5) | 1 | 192 | 58 | 184 | 8 | 0 | 125,984 / 27,184 | 0 | 0 | 5.33 |
| Pin only (T = 0.5) | 2 | 192 | 55 | 178 | 14 | 0 | 121,968 / 25,104 | 0 | 0 | 6.73 |
| Pin only (T = 0.5) | 3 | 192 | 51 | 179 | 13 | 0 | 115,328 / 44,704 | 0 | 0 | 7.27 |
| Reorder only | 1 | 0 | 0 | 0 | 0 | 0 | 0 / 67,168 | 135 | 0 | 12.94 |
| Reorder only | 2 | 0 | 0 | 0 | 0 | 0 | 0 / 70,832 | 138 | 0 | 16.45 |
| Reorder only | 3 | 0 | 0 | 0 | 0 | 0 | 0 / 68,816 | 132 | 0 | 10.59 |
| Pin + reorder (T = 0.5) | 1 | 192 | 65 | 184 | 8 | 0 | 136,032 / 45,008 | 150 | 0 | 20.74 |
| Pin + reorder (T = 0.5) | 2 | 192 | 61 | 187 | 5 | 0 | 133,104 / 46,720 | 145 | 0 | 17.27 |
| Pin + reorder (T = 0.5) | 3 | 192 | 47 | 179 | 13 | 0 | 109,104 / 63,440 | 151 | 0 | 18.57 |

## Plots

Mean over pause seeds 1–3, bars show min–max. The pin and pin + reorder lines use T = 1 at
A = 8 and T = 0.5 at A = 12.

![Throughput vs agents](ablation-1-throughput.png)

![Prefix-cache hit rate vs agents](ablation-1-hit-rate.png)

![Waiting requests, mean, vs agents](ablation-1-waiting-mean.png)

Generated with:

```
python -m kvlease.bench.plots --out docs/runs/ablation-1 --note "workload seed 1, pause seeds 1–3" \
  --label llama8b-awq-1024=Stock \
  --label "llama8b-awq-1024-ttl1=Pin only (T = 1 / 0.5)" --label "llama8b-awq-1024-ttl0.5=Pin only (T = 1 / 0.5)" \
  --label "llama8b-awq-1024-ttl0-reorder=Reorder only" \
  --label "llama8b-awq-1024-ttl1-reorder=Pin + reorder (T = 1 / 0.5)" \
  --label "llama8b-awq-1024-ttl0.5-reorder=Pin + reorder (T = 1 / 0.5)" \
  results/abl-stock-a*-p*.jsonl results/abl-pin-t*-p*.jsonl results/abl-reorder-a*-p*.jsonl \
  results/abl-pinreorder-*-p*.jsonl
```

## Files

Results on the lab: `results/abl-{config}-a{A}-p{P}.jsonl` with config in stock, pin-t1, pin-t0.5,
reorder, pinreorder-t1, pinreorder-t0.5; warm-ups in `results/abl-{config}-warmup.jsonl`. Each
file's run record holds the workload, generator settings (with the pause seed), filler seed and
the `/metrics` before/after diff.
