# TTL pin sweep 2: T = 0.5, 1, 2, 4 at A = 4, 6, 8, 12, 16

Date: 2026-12-19 to 2026-12-20, 21:24 to 00:08

Three runs per cell, warm-up after every server start, prefix cache reset before every run.
Numbers only. Sweep 1 is `ttl-sweep-1.md`; the stock baseline is `m3-sweep-1.md`.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| vLLM | fork `sarvesh-halbe/vllm-kvlease`, branch `ttl-pin` at `4549467` (v0.31.0 plus the KV pin and the pinned hit-token counter) |
| Install | `~/kvlease-ttl-env`, as in sweep 1 |
| Run configs | `configs/runs/llama8b-awq-1024-ttl{0.5,1,2,4}.json` |
| Server command | `~/kvlease-ttl-env/bin/vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024 --kv-pin-ttl T` |
| KV cache | B = 1,024 blocks of 16 tokens at every start |
| Workload | closed loop, `--agents A --workload-seed 1`: 48 jobs, 240 turns, 192 pinnable turns; fresh filler seed per run |
| kv-lease | branch `ttl-pin` at `8576053` |
| Script | `results/sweep-ttl2.sh` on the lab, log `results/sweep-ttl2.out` |

Order: for each T, start the server, do one A = 8 warm-up run (not measured), then round 1 for
A = 4, 6, 8, 12, 16, then round 2, then round 3. The script checked that no other process was on
the GPU before each start, and started the stock server again at the end.

Stock columns are the means of the three workload-seed-1 runs in `m3-sweep-1.md`. TTL cells are
mean (min–max) over 3 runs.

Every run: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%. Prefill computed
(prompt tokens minus cached tokens) equals prefix-cache queries minus hits from `/metrics`, and pins
created equals the sum of the three release counts.

Pinned / unpinned hit tokens: `vllm:kv_pin_hit_tokens_total` counts, at each admission, the
prefix-cache hit tokens that sit in blocks a pin holds (any job's pin). Unpinned is the run's
prefix-cache hits minus that.

## Results

### A = 4

| | Hit rate | Prefill computed | Waiting mean | TTFT mean (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 76.9% | 121,984 | 0.00 | 153 | 12.06 | 18.33 | 0.318 |
| T = 0.5 | 77.0% (77.0–77.0) | 121,674 (121,668–121,682) | 0.00 (0.00–0.00) | 153 (150–154) | 12.04 (12.03–12.06) | 18.33 (18.30–18.38) | 0.319 (0.318–0.320) |
| T = 1 | 77.0% (77.0–77.0) | 121,675 (121,668–121,687) | 0.00 (0.00–0.00) | 155 (153–157) | 12.06 (12.04–12.07) | 18.35 (18.32–18.39) | 0.318 (0.318–0.319) |
| T = 2 | 77.0% (77.0–77.0) | 121,675 (121,670–121,683) | 0.00 (0.00–0.00) | 152 (151–153) | 12.05 (12.04–12.07) | 18.18 (18.09–18.32) | 0.318 (0.318–0.318) |
| T = 4 | 77.0% (77.0–77.0) | 121,670 (121,666–121,673) | 0.00 (0.00–0.00) | 153 (151–157) | 12.03 (12.02–12.04) | 18.08 (17.92–18.33) | 0.318 (0.318–0.319) |

### A = 6

| | Hit rate | Prefill computed | Waiting mean | TTFT mean (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 70.4% | 156,645 | 0.02 | 223 | 13.74 | 20.37 | 0.422 |
| T = 0.5 | 72.2% (72.1–72.5) | 146,703 (145,252–147,552) | 0.02 (0.02–0.03) | 211 (211–212) | 13.60 (13.58–13.61) | 19.84 (19.66–20.17) | 0.428 (0.428–0.428) |
| T = 1 | 73.6% (73.5–73.7) | 139,470 (138,962–140,120) | 0.02 (0.02–0.02) | 202 (200–204) | 13.45 (13.44–13.46) | 19.77 (19.75–19.81) | 0.432 (0.432–0.433) |
| T = 2 | 74.7% (74.6–75.0) | 133,446 (132,150–134,486) | 0.02 (0.02–0.02) | 194 (193–196) | 13.32 (13.30–13.33) | 19.37 (19.29–19.43) | 0.437 (0.436–0.437) |
| T = 4 | 76.3% (76.3–76.3) | 125,146 (125,033–125,361) | 0.02 (0.02–0.02) | 187 (184–191) | 13.11 (13.09–13.15) | 19.05 (19.03–19.08) | 0.444 (0.442–0.444) |

### A = 8

| | Hit rate | Prefill computed | Waiting mean | TTFT mean (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 50.2% | 263,292 | 0.15 | 452 | 18.02 | 26.26 | 0.418 |
| T = 0.5 | 55.0% (54.1–55.4) | 237,918 (235,477–242,510) | 0.28 (0.24–0.30) | 491 (484–503) | 17.37 (17.33–17.46) | 23.96 (22.96–25.25) | 0.431 (0.430–0.433) |
| T = 1 | 61.9% (60.6–63.5) | 201,568 (192,680–208,247) | 0.47 (0.44–0.51) | 557 (526–579) | 16.69 (16.50–16.93) | 23.85 (22.86–24.51) | 0.448 (0.441–0.453) |
| T = 2 | 65.4% (65.4–65.4) | 183,005 (182,983–183,033) | 0.69 (0.69–0.69) | 683 (680–686) | 16.79 (16.78–16.79) | 24.43 (24.41–24.44) | 0.442 (0.442–0.442) |
| T = 4 | 66.7% (66.7–66.7) | 176,125 (176,115–176,140) | 1.38 (1.37–1.39) | 1,027 (1,027–1,027) | 17.89 (17.88–17.89) | 25.62 (25.62–25.62) | 0.416 (0.416–0.416) |

### A = 12

| | Hit rate | Prefill computed | Waiting mean | TTFT mean (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 8.1% | 485,671 | 2.34 | 2,189 | 33.40 | 44.81 | 0.339 |
| T = 0.5 | 29.1% (29.1–29.1) | 374,788 (374,781–374,791) | 3.85 (3.84–3.86) | 2,895 (2,895–2,895) | 31.17 (31.17–31.18) | 41.40 (41.40–41.40) | 0.358 (0.358–0.358) |
| T = 1 | 33.1% (31.2–35.9) | 353,348 (338,615–363,441) | 5.27 (5.25–5.33) | 3,768 (3,587–3,866) | 33.43 (32.40–33.99) | 44.57 (44.02–45.66) | 0.339 (0.332–0.350) |
| T = 2 | 26.8% (26.8–26.8) | 387,036 (387,030–387,045) | 7.94 (7.93–7.96) | 7,460 (7,460–7,460) | 49.48 (49.48–49.48) | 69.53 (69.52–69.54) | 0.233 (0.233–0.233) |
| T = 4 | 18.2% (18.2–18.2) | 432,035 (432,031–432,041) | 8.80 (8.79–8.80) | 9,414 (9,414–9,415) | 58.53 (58.52–58.53) | 78.55 (78.54–78.56) | 0.199 (0.199–0.199) |

### A = 16

| | Hit rate | Prefill computed | Waiting mean | TTFT mean (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | 5.7% | 498,565 | 5.74 | 4,289 | 44.47 | 59.58 | 0.332 |
| T = 0.5 | 23.9% (23.9–23.9) | 402,162 (402,153–402,167) | 9.13 (9.12–9.14) | 6,624 (6,624–6,625) | 48.30 (48.30–48.31) | 62.14 (62.13–62.16) | 0.309 (0.309–0.309) |
| T = 1 | 19.4% (19.4–19.4) | 425,798 (425,796–425,800) | 10.80 (10.79–10.80) | 9,239 (9,239–9,239) | 59.36 (59.36–59.36) | 81.20 (81.19–81.20) | 0.252 (0.252–0.252) |
| T = 2 | 11.0% (10.9–11.2) | 470,265 (469,126–470,836) | 12.19 (12.16–12.20) | 12,965 (12,808–13,044) | 76.57 (75.87–76.91) | 102.72 (99.88–104.14) | 0.199 (0.197–0.201) |
| T = 4 | 8.7% (8.7–8.7) | 482,291 (482,288–482,293) | 12.62 (12.62–12.62) | 14,758 (14,758–14,758) | 84.84 (84.84–84.84) | 113.11 (113.10–113.12) | 0.178 (0.178–0.178) |

### Plots

Means over the three runs per cell (stock: the three workload-seed-1 runs of `m3-sweep-1.md`),
with min–max bars. Made with `python -m kvlease.bench.plots`.

![Throughput vs agents](ttl-sweep-2-throughput.png)

![Prefix-cache hit rate vs agents](ttl-sweep-2-hit-rate.png)

![Waiting requests, mean, vs agents](ttl-sweep-2-waiting-mean.png)

### Pin counters and pinned / unpinned hit tokens

All 192 pinnable turns were pinned in every run. Where a cell shows one number, all three runs had that value.

| A | T | Reused | Released on expiry | Released under pressure | Released by next turn | Hit tokens from pinned blocks | Hit tokens from unpinned blocks |
|---|---|---|---|---|---|---|---|
| 4 | 0.5 | 66.3 (64–68) | 192 | 0 | 0 | 148,272 (142,736–152,544) | 258,523 (254,256–264,064) |
| 4 | 1 | 98.3 (98–99) | 184.3 (184–185) | 0 | 7.7 (7–8) | 217,381 (216,384–219,328) | 189,413 (187,472–190,416) |
| 4 | 2 | 147 (146–148) | 114.3 (113–117) | 0 | 77.7 (75–79) | 311,547 (309,648–313,136) | 95,248 (93,648–97,152) |
| 4 | 4 | 179.3 (179–180) | 27.7 (27–29) | 0 | 164.3 (163–165) | 380,123 (379,296–381,776) | 26,677 (25,024–27,504) |
| 6 | 0.5 | 57.7 (57–58) | 192 | 0 | 0 | 129,819 (127,888–130,784) | 251,947 (250,384–253,024) |
| 6 | 1 | 96.7 (96–97) | 190 | 0 | 2 | 213,291 (212,032–213,920) | 175,707 (175,216–176,320) |
| 6 | 2 | 145 | 123.3 (123–124) | 0 | 68.7 (68–69) | 307,163 (307,152–307,184) | 87,861 (86,832–89,136) |
| 6 | 4 | 179.7 (179–180) | 33 | 0 | 159 | 380,880 (379,216–381,712) | 22,437 (21,712–23,888) |
| 8 | 0.5 | 61.3 (60–63) | 190.3 (189–191) | 1.7 (1–3) | 0 | 138,027 (134,608–142,000) | 152,523 (143,952–158,096) |
| 8 | 1 | 94 (92–97) | 184 (183–186) | 6.3 (5–8) | 1.7 (1–3) | 206,725 (202,736–212,656) | 120,176 (115,440–123,136) |
| 8 | 2 | 135 | 137.7 (137–138) | 19 | 35.3 (35–36) | 286,736 | 58,731 (58,704–58,752) |
| 8 | 4 | 155 | 42 | 42 | 108 | 325,211 (325,200–325,216) | 27,131 (27,120–27,136) |
| 12 | 0.5 | 62 | 184 | 8 | 0 | 140,064 | 13,616 |
| 12 | 1 | 67.7 (63–74) | 158 (152–167) | 33.7 (24–40) | 0.3 (0–1) | 151,968 (142,672–163,856) | 23,152 (21,104–26,000) |
| 12 | 2 | 49 | 86 | 100 | 6 | 112,112 | 29,323 (29,312–29,328) |
| 12 | 4 | 34 | 35 | 148 | 9 | 83,504 | 12,928 |
| 16 | 0.5 | 49 | 168 | 24 | 0 | 113,984 | 12,320 |
| 16 | 1 | 33 | 124 | 68 | 0 | 80,704 | 21,968 |
| 16 | 2 | 19 (18–21) | 63.7 (63–65) | 126 (124–127) | 2.3 (2–3) | 52,123 (50,256–55,856) | 6,080 (3,488–7,376) |
| 16 | 4 | 14 | 18 | 165 | 9 | 40,480 | 5,696 |

## Findings

1. Best T per A, against the stock means:

   | A | Highest hit rate | Highest throughput | Lowest job time mean | Lowest TTFT mean |
   |---|---|---|---|---|
   | 4 | all T 77.0% (stock 76.9%) | T = 0.5, 0.319 (stock 0.318) | T = 4, 12.03 s (stock 12.06) | T = 2, 152 ms (stock 153) |
   | 6 | T = 4, 76.3% (stock 70.4%) | T = 4, 0.444 (stock 0.422) | T = 4, 13.11 s (stock 13.74) | T = 4, 187 ms (stock 223) |
   | 8 | T = 4, 66.7% (stock 50.2%) | T = 1, 0.448 (stock 0.418) | T = 1, 16.69 s (stock 18.02) | stock, 452 ms (T = 0.5: 491) |
   | 12 | T = 1, 33.1% (stock 8.1%) | T = 0.5, 0.358 (stock 0.339) | T = 0.5, 31.17 s (stock 33.40) | stock, 2,189 ms (T = 0.5: 2,895) |
   | 16 | T = 0.5, 23.9% (stock 5.7%) | stock, 0.332 (T = 0.5: 0.309) | stock, 44.47 s (T = 0.5: 48.30) | stock, 4,289 ms (T = 0.5: 6,624) |

2. At A = 4, total prefix-cache hit tokens (pinned plus unpinned) are 406,795, 406,794, 406,795
   and 406,800 for T = 0.5, 1, 2 and 4, against 405,856–406,800 (mean 406,485) for stock. The pinned
   share goes from 148,272 to 380,123 tokens as T goes from 0.5 to 4. Pressure releases are 0 at
   every T.

3. A = 12 and 16 at T = 2 and 4:

   | A | T | Released under pressure | Reused | Waiting mean | Throughput (jobs/s) | Job time mean (s) |
   |---|---|---|---|---|---|---|
   | 12 | stock | – | – | 2.34 | 0.339 | 33.40 |
   | 12 | 2 | 100 | 49 | 7.94 | 0.233 | 49.48 |
   | 12 | 4 | 148 | 34 | 8.80 | 0.199 | 58.53 |
   | 16 | stock | – | – | 5.74 | 0.332 | 44.47 |
   | 16 | 2 | 126 | 19 | 12.19 | 0.199 | 76.57 |
   | 16 | 4 | 165 | 14 | 12.62 | 0.178 | 84.84 |

4. Cells whose hit rate, throughput and job time mean are equal across all three runs (to the
   precision shown): A = 8 at T = 2 and 4; A = 12 at T = 0.5, 2 and 4; A = 16 at T = 0.5, 1 and 4.
   Turn by turn, across the three runs of A = 8 T = 4, A = 12 T = 2 and A = 16 T = 4: every turn
   ran on the same agent (240 of 240), had the same cached tokens (238, 239 and 240 of 240), and
   started within 22, 27 and 16 ms of its counterparts; prompt tokens differ by at most 2 per turn.
   For comparison, A = 8 T = 1 had 126 of 240 turns on the same agent and start-time spreads up
   to 7.5 s, and A = 12 T = 1 had 165 of 240 and up to 9.0 s.

## Seeds

Workload seed 1 for every run. Filler seeds (r1, r2, r3):

| T | A = 4 | A = 6 | A = 8 | A = 12 | A = 16 |
|---|---|---|---|---|---|
| 0.5 | 2073809490, 975799748, 1626366068 | 632810467, 1246798535, 2097332218 | 464993206, 204771270, 1470334832 | 177466563, 1330068088, 1935039676 | 696351895, 2142004570, 1867933694 |
| 1 | 1580069699, 412427900, 493758218 | 216350653, 446999674, 506673826 | 1414336794, 1976307721, 232603648 | 1941349295, 2110944141, 283751917 | 992277360, 623270320, 1924230805 |
| 2 | 1853055746, 1423072580, 1201707076 | 287431571, 1651301140, 1658978954 | 509257189, 875807696, 1653888865 | 428912605, 2096184047, 1165647090 | 411441243, 10049623, 286756689 |
| 4 | 840925881, 1145130331, 478486637 | 1933042264, 1457175980, 1901011786 | 1632812996, 1452862165, 1958497217 | 339251377, 44923515, 497687344 | 1803338223, 583537163, 1023560921 |

Warm-ups (A = 8, not used): T = 0.5 1435052246, T = 1 1399902875, T = 2 1505343856,
T = 4 1316665235.

Files on the lab: `results/ttl{T}-a{A}-r{R}.jsonl` with their `.workload.json`, and
`results/ttl{T}-warmup2.jsonl`.
