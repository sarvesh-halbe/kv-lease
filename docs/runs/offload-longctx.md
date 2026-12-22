# Offload with longer conversations: A = 8, 12–16 turns per job

Date: 2026-12-21, 15:54 to 18:52

Four configs at A = 8 on the long-context workload (`configs/longctx.json`), exponential pauses, each
run once per pause seed 1, 2 and 3: 12 runs. Every config is paired with stock at the same pause
seed, and the pin configs also with stock + offload. Numbers only. A first attempt earlier the same
day stopped at a 15-minute limit (section at the end); this run used a 35-minute limit per run.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease` in `~/kvlease-ttl-env`: branch `ttl-adaptive` at `139152b` for T = 2, branch `ttl-offload-aware` at `bb3a36c` for adaptive |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 16368 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 6 server starts |
| Workload | closed loop, `--agents 8 --workload-seed 1 --pause-seed P --like configs/longctx.json`: 48 jobs, 668 turns, 620 pinnable turns; exponential pauses, mean 1.47 s; fresh filler seed per run |
| kv-lease | branch `ttl-pin` at `459cc2f` |
| Scripts | `results/lc-phase1.sh`, `results/lc-phase2.sh` (helpers in `results/lc-common.sh`) on the lab, logs `results/lc-phase1.out`, `results/lc-phase2.out` |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock | `llama8b-awq-1024-ml16k.json` | none (stock vLLM) |
| Stock + offload | `llama8b-awq-1024-ml16k-offload20.json` | stock vLLM with `--kv-offloading-size 20` |
| Pin + reorder + offload (T = 2) | `llama8b-awq-1024-ml16k-ttl2-reorder-mw5-offload20.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |
| Adaptive + reorder + offload (auto) | `llama8b-awq-1024-ml16k-adaptive-reorder-mw5-offload20.json` | `--kv-pin-ttl 0.0 --kv-pin-policy adaptive --kv-pin-ttl-max 4.0 --kv-pin-benefit auto --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |

`serve.py` on `ttl-pin` gained the `kv_pin_benefit` key for this run (cherry-picked from
`offload-aware`, `e5f89db`).

Order: stock, stock + offload, T = 2, each with one server start, one A = 8 warm-up on pause seed 4
(not measured), then pause seeds 1, 2, 3. Then adaptive: for each pause seed a fresh server, an
A = 8 warm-up on pause seed 4 (not measured), one measured run, stop. Before adaptive,
`~/vllm-kvlease` was checked for local changes (none), checked out detached at `bb3a36c`, and
`--kv-pin-benefit auto` was confirmed to parse; after the last run it was switched back to
`ttl-adaptive` at `139152b`. The prefix cache and its CPU copy are reset before every run. Every run
was wrapped in `timeout 2100` (35 minutes); the longest took 16 min 35 s (stock).

Stock waiting line, from the first stock run (pause seed 1): waiting mean 3.95, peak 7.

Checks:
- Every run, warm-ups included: 48 of 48 jobs, 668 turns, 0 errors, turn-1 prefix hit rate 2.2%.
- Prefill computed equals prefix-cache queries minus GPU hits minus CPU hits from `/metrics`.
- Offload stored and loaded bytes are above 0 in every offload run.
- T = 2 runs: 620 pins created, equal to the sum of the three release counts.
- Adaptive runs: the run record's server command has `--kv-pin-benefit auto`; created + skipped =
  620; the chosen-T histogram count equals created; created equals the sum of the release counts.
- No server log has a "using recompute" warning or "cudaHostRegister failed".
- nvidia-smi showed no compute process before the first start and after the last stop.

Run time per measured run: stock 16 min 28 s to 16 min 35 s; stock + offload 7 min 6 s to 7 min
11 s; T = 2 7 min 59 s to 8 min 9 s; adaptive 7 min 13 s to 7 min 14 s.

## Generator flags

`make_agents` and `run.py --agents` have no flags for turns per job or token lengths. They
copy the min..max ranges from a reference trace, given by `--like` (default
`configs/smoke.json`). The other flags are `--seed`/`--workload-seed` (job shapes, 1),
`--total-jobs` (48), `--pause-seed` and `--pause-dist` (exp).

| Setting, from `--like` | `configs/smoke.json` (current) | `configs/longctx.json` (new) |
|---|---|---|
| Turns per job | 4–6 | 12–16 |
| First input tokens | 1,041–1,723 | 1,041–1,723 |
| Tool output tokens per turn | 100–380 | 300–600 |
| Output tokens per turn | 41–119 | 41–119 |
| Tool pause mean (s) | 1.467 | 1.467 |

With workload seed 1 and 48 jobs, not counting chat-template tokens:

| | `smoke.json` | `longctx.json` |
|---|---|---|
| Turns (pinnable) | 240 (192) | 668 (620) |
| Final-turn history, mean | 2,748 | 8,254 (3.0×) |
| Final-turn history, max | 3,644 | 9,790 |
| Prompt tokens over all turns | 510,545 | 3,251,276 (6.4×) |

`configs/longctx.json` is a two-job trace that holds only the ranges (one job at each end). The
longest prompts are over the 8,192 tokens the 8B configs allow, so the new run configs
(`llama8b-awq-1024-ml16k.json`, `-ml16k-offload20.json`, `-ml16k-ttl2-reorder-mw5-offload20.json`,
`-ml16k-adaptive-reorder-mw5-offload20.json`) set `max_model_len` to 16,368, the most that 1,024
blocks of 16 tokens allow (vLLM refused 16,384: "the estimated maximum model length is 16368"). Everything else is as in overnight-1.

## Vs stock

Paired difference vs stock, same pause seed:

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) | Job time mean vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 3.6% (3.1% to 4.3%) | 3,221,558 (3,199,450 to 3,240,862) | 3.94 (3.87 to 3.99) | 10.7 (9.0 to 12.0) | 7,434 (7,371 to 7,478) | 17,911 (17,338 to 18,919) | 158.80 (158.31 to 159.50) | 197.99 (196.05 to 199.84) | 0.048 (0.048 to 0.049) | – |
| Stock + offload | +84.2 pp (+83.5 pp to +84.7 pp) | -2,813,339 (-2,832,761 to -2,791,355) | -1.00 (-1.04 to -0.97) | +2.0 (+1.0 to +3.0) | -5,315 (-5,327 to -5,296) | -10,932 (-11,726 to -9,692) | -91.04 (-91.41 to -90.48) | -113.02 (-116.75 to -108.02) | +0.064 (+0.063 to +0.065) | -57.3% (-57.5% to -57.2%) |
| Pin + reorder + offload (T = 2) | +84.5 pp (+83.8 pp to +85.0 pp) | -2,823,997 (-2,842,818 to -2,801,603) | -0.26 (-0.28 to -0.24) | -0.3 (-2.0 to +1.0) | -4,607 (-4,682 to -4,568) | -8,935 (-9,170 to -8,599) | -82.17 (-83.25 to -81.14) | -102.03 (-104.19 to -99.59) | +0.051 (+0.050 to +0.052) | -51.7% (-52.5% to -51.3%) |
| Adaptive + reorder + offload (auto) | +84.2 pp (+83.6 pp to +84.8 pp) | -2,816,190 (-2,835,813 to -2,793,351) | -0.93 (-0.95 to -0.89) | +6.0 (+2.0 to +9.0) | -5,294 (-5,349 to -5,227) | -10,765 (-11,828 to -9,844) | -90.28 (-90.97 to -89.85) | -111.33 (-113.86 to -108.66) | +0.062 (+0.062 to +0.062) | -56.9% (-57.4% to -56.4%) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored / loaded (GiB) | Reload (s/token) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock | – | – | – | – | – | – | – | – | – | – | 3.6% (3.1% to 4.3%) | 3.6% (3.1% to 4.3%) | 0 (0 to 0) | 0.00 (0.00 to 0.00) / 0.00 (0.00 to 0.00) | – |
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 5.1% (4.7% to 6.0%) | 87.8% (87.8% to 87.8%) | 2,763,056 (2,733,744 to 2,778,544) | 49.47 (49.47 to 49.47) / 337.81 (334.19 to 339.71) | 4.93e-06 (4.93e-06 to 4.93e-06) |
| Pin + reorder + offload (T = 2) | 620 (620 to 620) | 0 (0 to 0) | 160 (153 to 166) | 91 (86 to 101) | 446 (438 to 453) | 83 (81 to 87) | 649,371 (633,216 to 664,720) | 366 (361 to 373) | 172 (163 to 184) | 8.75 (8.05 to 9.65) | 23.2% (22.3% to 24.3%) | 88.1% (88.1% to 88.1%) | 2,169,173 (2,133,664 to 2,200,256) | 49.47 (49.46 to 49.47) / 269.99 (264.49 to 274.09) | 5.10e-06 (5.09e-06 to 5.13e-06) |
| Adaptive + reorder + offload (auto) | 77 (67 to 86) | 543 (534 to 553) | 64 (55 to 70) | 8 (6 to 9) | 17 (13 to 25) | 52 (44 to 58) | 224,955 (201,328 to 240,608) | 334 (329 to 339) | 77 (69 to 88) | 6.96 (6.68 to 7.35) | 11.0% (10.6% to 11.7%) | 87.9% (87.9% to 87.9%) | 2,568,512 (2,544,864 to 2,583,648) | 49.47 (49.47 to 49.47) / 320.30 (317.26 to 322.34) | 4.93e-06 (4.93e-06 to 4.94e-06) |

Chosen-T histogram, Adaptive + reorder + offload (auto) (pins per bin, summed over pause seeds 1–3; per-seed mean chosen T):

| ≤ 0.5 s | ≤ 1.0 s | ≤ 1.5 s | ≤ 2.0 s | ≤ 2.5 s | ≤ 3.0 s | ≤ 3.5 s | ≤ 4.0 s | Skipped (T = 0) | Mean T per seed (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 2 | 1 | 229 | 1628 | 4.00, 3.96, 3.98 |

## Vs stock + offload

Paired difference vs stock + offload, same pause seed:

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) | Job time mean vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload, mean (min to max) | 87.8% (87.8% to 87.8%) | 408,219 (408,095 to 408,461) | 2.94 (2.90 to 2.98) | 12.7 (12.0 to 13.0) | 2,120 (2,075 to 2,152) | 6,978 (6,097 to 7,645) | 67.76 (67.37 to 68.09) | 84.97 (83.08 to 88.03) | 0.112 (0.111 to 0.113) | – |
| Pin + reorder + offload (T = 2) | +0.3 pp (+0.3 pp to +0.3 pp) | -10,658 (-11,670 to -10,057) | +0.74 (+0.70 to +0.77) | -2.3 (-4.0 to -1.0) | +707 (+645 to +753) | +1,997 (+1,093 to +2,689) | +8.87 (+7.98 to +9.34) | +10.99 (+8.44 to +14.44) | -0.013 (-0.013 to -0.012) | +13.1% (+11.9% to +13.8%) |
| Adaptive + reorder + offload (auto) | +0.1 pp (+0.1 pp to +0.1 pp) | -2,851 (-3,505 to -1,996) | +0.07 (+0.03 to +0.10) | +4.0 (+1.0 to +6.0) | +20 (-23 to +69) | +168 (-152 to +757) | +0.76 (+0.26 to +1.39) | +1.69 (-0.63 to +5.28) | -0.001 (-0.002 to -0.001) | +1.1% (+0.4% to +2.0%) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Skipped | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) | GPU hit rate | GPU + CPU hit rate | CPU hit tokens | Stored / loaded (GiB) | Reload (s/token) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – | – | 5.1% (4.7% to 6.0%) | 87.8% (87.8% to 87.8%) | 2,763,056 (2,733,744 to 2,778,544) | 49.47 (49.47 to 49.47) / 337.81 (334.19 to 339.71) | 4.93e-06 (4.93e-06 to 4.93e-06) |
| Pin + reorder + offload (T = 2) | 620 (620 to 620) | 0 (0 to 0) | 160 (153 to 166) | 91 (86 to 101) | 446 (438 to 453) | 83 (81 to 87) | 649,371 (633,216 to 664,720) | 366 (361 to 373) | 172 (163 to 184) | 8.75 (8.05 to 9.65) | 23.2% (22.3% to 24.3%) | 88.1% (88.1% to 88.1%) | 2,169,173 (2,133,664 to 2,200,256) | 49.47 (49.46 to 49.47) / 269.99 (264.49 to 274.09) | 5.10e-06 (5.09e-06 to 5.13e-06) |
| Adaptive + reorder + offload (auto) | 77 (67 to 86) | 543 (534 to 553) | 64 (55 to 70) | 8 (6 to 9) | 17 (13 to 25) | 52 (44 to 58) | 224,955 (201,328 to 240,608) | 334 (329 to 339) | 77 (69 to 88) | 6.96 (6.68 to 7.35) | 11.0% (10.6% to 11.7%) | 87.9% (87.9% to 87.9%) | 2,568,512 (2,544,864 to 2,583,648) | 49.47 (49.47 to 49.47) / 320.30 (317.26 to 322.34) | 4.93e-06 (4.93e-06 to 4.94e-06) |

## First attempt (stopped)

Earlier on 2026-12-21 (14:12 to 14:27), one stock check at A = 8, pause seed 1, on a fresh server
with a 15-minute limit (`timeout 900`, script `results/lc-check.sh`) was killed at the limit with
606 of 668 turns done, so no results file was written. Server counters at that point: 2,987,924
prompt tokens, 57,680 prefix-cache hits (1.9%), 16 preemptions, 49,182 generated tokens.
