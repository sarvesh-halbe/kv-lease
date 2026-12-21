# Offload pressure: CPU offload size 2, 4, 8 and 16 GiB at A = 12

Date: 2026-12-21, 09:33 to 10:38

CPU offload sizes `--kv-offloading-size` 2, 4, 8 and 16 GiB, two configs each, at A = 12 with
exponential pauses, run once per pause seed 1, 2 and 3: 24 runs. Each run is paired with stock at
the same pause seed. Numbers only. Earlier offload runs (20 GiB): `overnight-1.md`.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Stock server | vLLM 0.31.0 in `~/kvlease-env` |
| Fork server | `sarvesh-halbe/vllm-kvlease`, branch `ttl-adaptive` at `139152b`, in `~/kvlease-ttl-env` (fixed T here) |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, plus the flags below |
| KV cache | B = 1,024 blocks of 16 tokens (16,384 tokens) at all 9 server starts |
| Workload | closed loop, `--agents 12 --workload-seed 1 --pause-seed P`: 48 jobs, 240 turns, 192 pinnable turns; exponential pauses, mean 1.47 s; fresh filler seed per run |
| kv-lease | branch `ttl-pin` at `1918531` |
| Script | `results/sweep-offload-pressure.sh` on the lab, log `results/sweep-offload-pressure.out` |

| Config | Run config (`configs/runs/`) | Server flags beyond the command |
|---|---|---|
| Stock | `llama8b-awq-1024.json` | none (stock vLLM) |
| Stock + offload, N GiB | `llama8b-awq-1024-offload{N}.json` | stock vLLM with `--kv-offloading-size N` |
| Pin + reorder + offload, N GiB | `llama8b-awq-1024-ttl2-reorder-mw5-offload{N}.json` | `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size N` |

Stock runs are overnight-1's `ov-stock-exp-a12-p{1,2,3}` (2026-12-20). They were reused, not rerun.
They have the same run config file, the same server command and env (`VLLM_SERVER_DEV_MODE=1`)
and the same stock venv, with no file in its site-packages changed since 2026-12-20 19:00. Between
kv-lease `e69850a` and `1918531` only `plots.py`, docs and new run configs changed.

Order: stock + offload 2 GiB, pin + reorder + offload 2 GiB, then the same two configs for 4, 8
and 16 GiB. For each config: start the server, do one A = 8 warm-up run with the default pauses
(not measured), then pause seed 1, 2, 3. The prefix cache and its CPU copy are reset before every
run. The script checked that no other process was on the GPU before each start and started the
stock server again at the end (10:38:34).

Safety check, after the first measured run (stock + offload 2 GiB, pause seed 1). vLLM 0.31.0
has no CPU eviction counter. Its `vllm:kv_offload_cpu_cache_usage_perc` gauge (and the read and
write usage gauges) read 0.0 when sampled after the run. So the check used the stored bytes and
the hit rate: stored 45.24 GiB into the 2 GiB cache, loaded 9.72 GiB, CPU hits 76,928 tokens.
The GPU + CPU hit rate was 25.7%, against 74.6% in the 20 GiB check. Passed (rule: stored at
least 6 GiB and hit rate below 74.6%).

Every run, warm-ups included: 48 of 48 jobs, 240 turns, 0 errors, turn-1 prefix hit rate 2.1%.
Prefill computed equals prefix-cache queries minus GPU hits minus CPU hits from `/metrics`. In
every pin run, pins created is 192 and equals the sum of the three release counts.

Hit rate in the results tables is GPU + CPU (`total_hit_rate`); for stock it is GPU hits only.
Longest TTFT is client side (request sent to first token). Longest queue wait is the fork's
`vllm:kv_queue_wait_max_seconds`. Aged counts requests moved to the front by
`--kv-reorder-max-wait`. Stored and loaded are `vllm:kv_offload_store_bytes_total` and
`vllm:kv_offload_load_bytes_total` over the run.

In the results tables, the stock row is mean (min to max) over pause seeds 1–3, and every other
row is the mean paired difference from stock at the same pause seed (min to max).

## Results

### 2 GiB

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 7.4% (5.3% to 8.9%) | 489,218 (481,444 to 500,653) | 2.44 (2.23 to 2.56) | 9.0 (6.0 to 14.0) | 2,264 (2,143 to 2,345) | 4,916 (4,685 to 5,047) | 33.74 (33.37 to 34.17) | 45.24 (44.36 to 46.60) | 0.332 (0.328 to 0.337) |
| Stock + offload | +17.0 pp (+14.9 pp to +18.6 pp) | -89,845 (-98,277 to -78,492) | -0.09 (-0.16 to -0.04) | -2.7 (-10.0 to +2.0) | -369 (-439 to -257) | +560 (-6 to +1,323) | -3.91 (-4.40 to -3.25) | -4.51 (-4.94 to -3.89) | +0.042 (+0.031 to +0.053) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | +47.4 pp (+45.0 pp to +49.0 pp) | -250,244 (-258,898 to -237,794) | +1.47 (+1.24 to +1.89) | -6.7 (-12.0 to -3.0) | +62 (-107 to +183) | +3,739 (+3,645 to +3,874) | -7.58 (-8.06 to -7.12) | -8.52 (-9.50 to -7.35) | +0.086 (+0.072 to +0.100) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 192 (192 to 192) | 127 (126 to 128) | 126 (115 to 135) | 40 (32 to 50) | 26 (20 to 31) | 271,851 (269,408 to 273,776) | 149 (147 to 152) | 51 (47 to 56) | 7.97 (7.88 to 8.12) |

### 4 GiB

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 7.4% (5.3% to 8.9%) | 489,218 (481,444 to 500,653) | 2.44 (2.23 to 2.56) | 9.0 (6.0 to 14.0) | 2,264 (2,143 to 2,345) | 4,916 (4,685 to 5,047) | 33.74 (33.37 to 34.17) | 45.24 (44.36 to 46.60) | 0.332 (0.328 to 0.337) |
| Stock + offload | +61.9 pp (+59.3 pp to +66.1 pp) | -327,340 (-349,460 to -313,475) | -0.70 (-0.80 to -0.63) | -0.7 (-3.0 to +1.0) | -1,377 (-1,495 to -1,263) | -689 (-818 to -459) | -14.22 (-15.36 to -13.33) | -18.20 (-19.95 to -16.10) | +0.235 (+0.198 to +0.276) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | +67.2 pp (+65.9 pp to +68.9 pp) | -355,076 (-364,311 to -348,248) | +1.17 (+0.96 to +1.31) | -8.0 (-13.0 to -5.0) | -557 (-571 to -537) | +2,128 (+1,720 to +2,790) | -12.18 (-12.57 to -11.90) | -12.74 (-14.26 to -11.97) | +0.174 (+0.162 to +0.181) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 192 (192 to 192) | 125 (119 to 130) | 109 (107 to 112) | 42 (39 to 47) | 40 (38 to 42) | 266,315 (253,328 to 275,264) | 150 (144 to 154) | 27 (22 to 31) | 6.83 (6.56 to 7.33) |

### 8 GiB

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 7.4% (5.3% to 8.9%) | 489,218 (481,444 to 500,653) | 2.44 (2.23 to 2.56) | 9.0 (6.0 to 14.0) | 2,264 (2,143 to 2,345) | 4,916 (4,685 to 5,047) | 33.74 (33.37 to 34.17) | 45.24 (44.36 to 46.60) | 0.332 (0.328 to 0.337) |
| Stock + offload | +67.1 pp (+65.7 pp to +69.2 pp) | -354,730 (-365,945 to -347,107) | -0.98 (-1.01 to -0.94) | -4.0 (-8.0 to 0.0) | -1,521 (-1,580 to -1,434) | -687 (-816 to -457) | -15.55 (-16.22 to -14.94) | -19.40 (-20.18 to -18.61) | +0.270 (+0.235 to +0.299) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | +68.7 pp (+67.2 pp to +70.8 pp) | -362,873 (-373,944 to -354,962) | +1.16 (+0.98 to +1.39) | -7.0 (-11.0 to -3.0) | -606 (-708 to -477) | +1,947 (+1,338 to +2,559) | -12.43 (-13.22 to -11.90) | -14.80 (-16.02 to -12.84) | +0.175 (+0.158 to +0.194) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 192 (192 to 192) | 127 (123 to 132) | 98 (85 to 116) | 54 (35 to 66) | 40 (37 to 41) | 270,613 (262,784 to 281,600) | 152 (150 to 157) | 24 (19 to 33) | 6.54 (5.98 to 7.04) |

### 16 GiB

| | Hit rate (GPU + CPU) | Prefill computed | Waiting mean | Preemptions | TTFT mean (ms) | Longest TTFT (ms) | Job time mean (s) | Job time p95 (s) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock, mean (min to max) | 7.4% (5.3% to 8.9%) | 489,218 (481,444 to 500,653) | 2.44 (2.23 to 2.56) | 9.0 (6.0 to 14.0) | 2,264 (2,143 to 2,345) | 4,916 (4,685 to 5,047) | 33.74 (33.37 to 34.17) | 45.24 (44.36 to 46.60) | 0.332 (0.328 to 0.337) |
| Stock + offload | +67.2 pp (+65.7 pp to +69.3 pp) | -354,944 (-366,315 to -347,138) | -0.89 (-0.98 to -0.80) | -2.3 (-3.0 to -2.0) | -1,511 (-1,558 to -1,433) | -690 (-823 to -458) | -15.53 (-16.14 to -14.92) | -20.01 (-20.25 to -19.72) | +0.270 (+0.243 to +0.292) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | +68.6 pp (+67.1 pp to +70.8 pp) | -362,738 (-373,998 to -354,648) | +1.04 (+0.87 to +1.15) | -8.0 (-14.0 to -4.0) | -657 (-706 to -612) | +1,881 (+1,336 to +2,200) | -12.72 (-13.20 to -12.37) | -15.15 (-16.60 to -13.35) | +0.183 (+0.166 to +0.193) |

Counters, mean over pause seeds 1–3 (min to max):

| Config | Pins created | Reused | Expired | Pressure | Next turn | Hit tokens pinned | Reorder moved | Aged | Longest queue wait (s) |
|---|---|---|---|---|---|---|---|---|---|
| Stock + offload | – | – | – | – | – | – | – | – | – |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 192 (192 to 192) | 127 (123 to 132) | 103 (84 to 116) | 47 (38 to 66) | 41 (38 to 44) | 269,739 (260,992 to 279,424) | 153 (144 to 160) | 23 (18 to 29) | 6.38 (5.99 to 6.70) |

### CPU cache by offload size

Mean over pause seeds 1–3 (min to max). The 20 GiB row is overnight-1's stock + offload at A = 12.

| Config | Offload size (GiB) | GPU + CPU hit rate | GPU hit rate | CPU hit tokens | Stored (GiB) | Loaded (GiB) | Throughput (jobs/s) |
|---|---|---|---|---|---|---|---|
| Stock | – | 7.4% (5.3% to 8.9%) | 7.4% (5.3% to 8.9%) | – | – | – | 0.332 (0.328 to 0.337) |
| Stock + offload | 2 | 24.4% (23.8% to 25.7%) | 9.1% (7.7% to 11.1%) | 80,763 (76,928 to 85,488) | 46.56 (45.24 to 47.33) | 10.16 (9.72 to 10.99) | 0.374 (0.359 to 0.385) |
| Stock + offload | 4 | 69.4% (68.2% to 71.4%) | 14.8% (12.9% to 16.8%) | 288,405 (271,584 to 299,920) | 19.17 (18.42 to 19.62) | 35.56 (33.27 to 36.71) | 0.568 (0.526 to 0.608) |
| Stock + offload | 8 | 74.6% (74.5% to 74.6%) | 14.5% (13.7% to 14.9%) | 317,413 (315,008 to 321,456) | 16.47 (16.47 to 16.47) | 38.85 (38.51 to 39.35) | 0.602 (0.564 to 0.631) |
| Stock + offload | 16 | 74.6% (74.6% to 74.6%) | 15.0% (14.5% to 15.5%) | 314,901 (312,272 to 317,504) | 16.47 (16.47 to 16.47) | 38.50 (38.14 to 38.79) | 0.602 (0.571 to 0.624) |
| Stock + offload | 20 | 74.6% (74.5% to 74.6%) | 14.5% (14.2% to 14.8%) | 317,600 (315,680 to 319,056) | 16.47 (16.47 to 16.47) | 39.11 (38.69 to 39.38) | 0.600 (0.565 to 0.627) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 2 | 54.8% (53.9% to 56.2%) | 53.2% (52.2% to 53.8%) | 8,240 (720 to 13,072) | 37.30 (36.09 to 38.84) | 1.21 (0.41 to 1.88) | 0.418 (0.400 to 0.438) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 4 | 74.6% (74.2% to 74.9%) | 53.7% (52.4% to 55.9%) | 110,747 (100,400 to 118,320) | 17.62 (17.35 to 17.91) | 13.72 (12.45 to 14.63) | 0.506 (0.490 to 0.518) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 8 | 76.1% (76.0% to 76.2%) | 53.7% (52.4% to 56.0%) | 118,203 (106,640 to 124,640) | 16.47 (16.47 to 16.47) | 14.90 (13.02 to 15.96) | 0.507 (0.486 to 0.526) |
| Pin + reorder + offload (T = 2, max-wait 5 s) | 16 | 76.1% (76.0% to 76.2%) | 53.3% (52.3% to 54.9%) | 120,213 (112,272 to 125,040) | 16.47 (16.47 to 16.47) | 14.92 (13.89 to 15.61) | 0.515 (0.494 to 0.530) |

## Plot

![Throughput vs CPU offload size](offload-pressure-throughput.png)

Generated with:

```
L=(--label llama8b-awq-1024=Stock)
for N in 2 4 8 16; do
  L+=(--label "llama8b-awq-1024-offload$N=Stock + offload"
      --label "llama8b-awq-1024-ttl2-reorder-mw5-offload$N=Pin + reorder + offload (T = 2, max-wait 5 s)")
done
python -m kvlease.bench.plot_offload --out docs/runs/offload-pressure-throughput.png \
  --note "A = 12, exponential pauses, pause seeds 1–3" "${L[@]}" \
  results/ov-stock-exp-a12-p*.jsonl results/op-stock-off*-a12-p*.jsonl results/op-pin-off*-a12-p*.jsonl
```

## Files

Results on the lab: `results/op-{stock-off|pin-off}{N}-a12-p{P}.jsonl` for N in 2, 4, 8, 16;
warm-ups in `results/op-{config}{N}-warmup.jsonl`; the safety check's gauges in
`results/op-safety-gauges.txt`. Each file's run record holds the workload, generator settings,
filler seed, server flags (with `kv_offloading_size`) and the `/metrics` before/after diff.
