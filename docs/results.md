# Results

Every number here comes from a run doc in `docs/runs/` (or `docs/router-sim.md`) and was
rechecked against the raw run files; the last section lists where sources disagree. A is the
number of concurrent agents. "Job time" is job completion time, first request to last token of
the job's last turn. Paired differences compare two configs on the same pause seed, as mean
(min to max) over pause seeds 1–3.

1. [Baseline load sweep](#1-baseline-load-sweep)
2. [Fixed TTL sweep](#2-fixed-ttl-sweep)
3. [Pin vs reorder ablation](#3-pin-vs-reorder-ablation)
4. [Adaptive TTL](#4-adaptive-ttl): [queueing term](#4a-queueing-term)
5. [CPU offload](#5-cpu-offload): [20 GiB](#5a-large-cpu-cache-20-gib), [small caches](#5b-small-cpu-caches-216-gib),
   [high load](#5c-high-load), [long conversations](#5d-long-conversations),
   [offload-aware adaptive](#5e-offload-aware-adaptive)
6. [Reload benchmark](#6-reload-benchmark)
7. [Routing](#7-routing): [simulation](#7a-simulation), [real check](#7b-real-check)
8. [Number check and disagreements](#8-number-check-and-disagreements)
9. [Setup and how to reproduce](#9-setup-and-how-to-reproduce)

## 1. Baseline load sweep

**Question.** How does stock vLLM behave as closed-loop agents are added to a fixed KV cache?

**Setup.** Stock vLLM 0.31.0, 8B model, 1,024 KV blocks (16,384 tokens). 48 jobs from workload
seed 1, whose own tool pauses are used; three runs per A with fresh filler text.

| A | Hit rate | Waiting mean | Job time mean (s) | Throughput (jobs/s) |
|---|---|---|---|---|
| 4 | 76.9% | 0.00 | 12.06 | 0.318 (0.318 to 0.319) |
| 6 | 70.4% | 0.02 | 13.74 | 0.422 (0.422 to 0.423) |
| 8 | 50.2% | 0.15 | 18.02 | 0.418 (0.418 to 0.419) |
| 12 | 8.1% | 2.34 | 33.40 | 0.339 (0.339 to 0.339) |
| 16 | 5.7% | 5.74 | 44.47 | 0.332 (0.332 to 0.332) |

**Finding.** Throughput peaks at A = 6 (0.422 jobs/s) and falls 19.7% to 0.339 at A = 12, as the
prefix-cache hit rate drops from 50.2% at A = 8 to 8.1% and a waiting line forms (2.34 mean).

![Throughput vs concurrent agents for stock vLLM, fixed T = 2 s pins with reorder, and stock vLLM with 20 GiB CPU offload](plots/agents.png)

*Stock throughput falls from 0.423 jobs/s at A = 6 to 0.332 at A = 12 and stays near 0.33 up to
A = 24. Pins with T = 2 s and reorder hold 0.440–0.458 from A = 6 to 16; a 20 GiB CPU offload
reaches 0.600–0.624 from A = 12 to 24. 8B model, 1,024 KV blocks, exponential pauses, pause seeds
1–3 (`overnight-1.md`, `offload-highload.md`).*

**Limits.** One workload seed in the main sweep (seeds 2 and 3 were run at A = 6, 8 and 12 only, with
throughput within 0.018 jobs/s of seed 1); the three repeats change only filler text and timing. A
job's peak history is about 2,900 tokens, so 16,384 tokens hold about 5–6 histories; the cliff's
position depends on that ratio.

Run doc: [`runs/m3-sweep-1.md`](runs/m3-sweep-1.md).

## 2. Fixed TTL sweep

**Question.** If a finished turn's KV blocks are pinned for T seconds, does the job's next turn
hit them, and what does holding them cost others?

**Setup.** Our vLLM fork with `--kv-pin-ttl T`, T = 0.5, 1, 2 and 4 s, A = 4 to 16; same workload as
section 1, three runs per cell. A pin is released on expiry, when the job's next turn finishes, or
under memory pressure. No reorder.

Throughput (jobs/s), mean of three runs:

| A | Stock | T = 0.5 | T = 1 | T = 2 | T = 4 |
|---|---|---|---|---|---|
| 4 | 0.318 | 0.319 | 0.318 | 0.318 | 0.318 |
| 6 | 0.422 | 0.428 | 0.432 | 0.437 | 0.444 |
| 8 | 0.418 | 0.431 | 0.448 | 0.442 | 0.416 |
| 12 | 0.339 | 0.358 | 0.339 | 0.233 | 0.199 |
| 16 | 0.332 | 0.309 | 0.252 | 0.199 | 0.178 |

**Finding.** Pins raise throughput by up to 5.2% at A = 6 (T = 4) and 7.2% at A = 8 (T = 1), but the
best T shrinks as load grows, and at A = 16 every T loses, by up to 46.4% (T = 4).

**Limits.** No pause seeds: each cell reuses workload seed 1's pauses, and several high-load cells
gave identical results in all three runs (`ttl-sweep-2.md`, finding 4), so their min–max ranges
understate the spread. Pin only; reorder changes the best T (section 8).

Run docs: [`runs/ttl-sweep-1.md`](runs/ttl-sweep-1.md) (one run per cell),
[`runs/ttl-sweep-2.md`](runs/ttl-sweep-2.md).

## 3. Pin vs reorder ablation

**Question.** Are pins, the queue reorder, or both needed?

**Setup.** Reorder (`--kv-reorder`) puts requests of jobs that hold a pin first in the waiting
queue, then orders the rest by job arrival; max-wait 0 (no ageing). A = 8 with T = 1 s and A = 12
with T = 0.5 s, the best T from section 2. Pause seeds 1–3, each run paired with stock.

| Config | A = 8: job time vs stock | A = 8: throughput | A = 12: job time vs stock | A = 12: throughput |
|---|---|---|---|---|
| Stock | 18.27 s | 0.410 | 33.58 s | 0.334 |
| Pin only | −4.4% (−5.6% to −3.3%) | 0.432 | −5.8% (−6.3% to −5.4%) | 0.356 |
| Reorder only | +1.0% (+0.3% to +1.6%) | 0.408 | −1.9% (−3.1% to +0.3%) | 0.341 |
| Pin + reorder | −6.9% (−9.0% to −5.2%) | 0.442 | −14.1% (−15.3% to −12.5%) | 0.382 |

**Finding.** At A = 12, pin + reorder cut job time by 14.1%, more than pin alone (5.8%) and reorder
alone (1.9%) added together.

![Throughput of stock, pin only, reorder only and pin + reorder at A = 8 and A = 12](plots/ablation.png)

*Pin + reorder gives the highest throughput at both loads: 0.442 jobs/s vs 0.410 for stock at
A = 8 (T = 1 s), and 0.382 vs 0.334 at A = 12 (T = 0.5 s). Reorder alone does nothing at A = 8
(0.408). 8B model, 1,024 KV blocks, no offload, pause seeds 1–3 (`ablation-1.md`).*

**Limits.** Without ageing, reorder starves some requests: at A = 12 pin + reorder raised the
longest TTFT by 14.3 s (+12.3 to +16.5 s). Later runs add `--kv-reorder-max-wait 5`. Two loads and
one T each.

Run doc: [`runs/ablation-1.md`](runs/ablation-1.md).

## 4. Adaptive TTL

**Question.** Can the engine choose T per turn, instead of a fixed T tuned per load?

**Setup.** `--kv-pin-policy adaptive --kv-pin-ttl-max 4`: at the end of each turn the fork compares
the recompute a pin would save with the cost of holding its blocks while others wait, learning both
online, and picks T between 0 (no pin) and 4 s. Each adaptive run starts from a fresh server and a
warm-up on pause seed 4. A = 6 to 16, exponential pauses, pause seeds 1–3, paired with stock.

Job time vs stock:

| Config | A = 6 | A = 8 | A = 12 | A = 16 |
|---|---|---|---|---|
| Fixed T = 2 + reorder | −4.1% | −10.6% | −26.7% | −28.4% |
| Best T from section 2 + reorder (T = 4, 1, 0.5, 0.5) | −4.9% | −7.5% | −15.2% | −16.8% |
| Adaptive | −4.9% | −8.1% | −4.8% | −1.0% |
| Adaptive + reorder | −5.0% | −11.9% | −9.3% | −6.7% |

**Finding.** Adaptive + reorder matched or beat the fixed configs at A = 6 and 8, but at A = 12 and 16
it pinned only 73 and 30 of 192 turns and cut job time by 9.3% and 6.7%, against 26.7% and 28.4% for
fixed T = 2 + reorder. With the queueing term of section 4a it pinned 189 and 127 of 192.

**Limits.** With exponential pauses the chosen T was almost always 0 or 4 s. With a mix of short
and long pauses (70% mean 0.3 s, 30% mean 4.2 s), adaptive + reorder chose a mean T of 0.86–1.50 s
at A = 12 and was within one point of the best fixed T (−28.5% vs −27.6% job time). Max-wait 5 s
changed adaptive + reorder at A = 12 from −9.3% to −10.0%.

Run doc: [`runs/overnight-1.md`](runs/overnight-1.md).

### 4a. Queueing term

**Question.** If adaptive also counts the queue wait that a lost cache adds, does it pin enough at
high load?

**Setup.** Fork branch `ttl-queue-term` at `446e245`, `--kv-pin-queue-term` with no cap on Q: the
gain of a pin becomes c·L + η·Q, where Q is the recent mean queue wait of returning turns whose job
held no pin and η is learned from finished jobs (`decisions.md`). Adaptive + reorder with the term
off and on, against stock and fixed T = 2 + reorder, all reorder configs with max-wait 0 as in
overnight-1. No offload, A = 12 and 16, exponential pauses, pause seeds 1–3, paired with stock; each
adaptive run starts from a fresh server and a warm-up on pause seed 4. The prediction was written
before the runs.

![Mean job time of stock, fixed T = 2 s + reorder, and adaptive + reorder with the queueing term off and on, at A = 12 and A = 16](plots/queue.png)

| Config | Job time vs stock, A = 12 | A = 16 | Pins created of 192, A = 12 | A = 16 | Longest TTFT vs stock, A = 12 | A = 16 | Longest queue wait (s), A = 12 | A = 16 |
|---|---|---|---|---|---|---|---|---|
| Stock (job time, longest TTFT) | 33.76 s | 44.40 s | – | – | 4.99 s | 7.71 s | – | – |
| Fixed T = 2 + reorder | −26.7% (−28.0% to −24.9%) | −27.9% (−28.5% to −27.6%) | 192 | 192 | +13.58 s | +17.72 s | 17.93 | 24.52 |
| Adaptive + reorder, term off | −12.3% (−15.3% to −8.3%) | −7.3% (−7.7% to −7.0%) | 82 | 32 | +11.93 s | +30.07 s | 16.47 | 36.93 |
| Adaptive + reorder, term on | −29.7% (−30.4% to −28.7%) | −20.9% (−24.1% to −16.2%) | 189 | 127 | +12.29 s | +20.57 s | 16.49 | 27.32 |

**Finding.** The term beat term off on job time in every pause seed: −17.9% to −22.3% at A = 12 and
−9.9% to −18.3% at A = 16. Against fixed T = 2 + reorder it was 4.1% faster at A = 12 (23.73 s vs
24.74 s) and 9.8% slower at A = 16 (35.14 s vs 32.00 s). Mean Q was 1.53 s at A = 12 and 1.27 s at
A = 16; mean η was 0.837.

**Limits.** The prediction that term on would land between term off and T = 2 held at A = 16 and
missed at A = 12, where it beat both. Without max-wait, the longest queue wait was 16.49 s at A = 12
and 27.32 s at A = 16 with the term on. With CPU offload the term is untested: the offload grid in
the plan was not run, and section 5e ran without it. One workload seed, two loads.

Run doc: [`runs/adaptive-queue-1.md`](runs/adaptive-queue-1.md); plan and prediction:
[`queue-term-plan.md`](queue-term-plan.md), section "No-offload grid".

## 5. CPU offload

vLLM 0.31.0's `--kv-offloading-size N` keeps a copy of evicted KV blocks in N GiB of pinned CPU
memory and copies them back on a prefix hit.

### 5a. Large CPU cache (20 GiB)

**Question.** Does a CPU copy of the cache remove the need for pins?

**Setup.** Stock + offload 20 GiB and pin + reorder + offload (best T: 1 s at A = 8, 0.5 s at A = 12),
pause seeds 1–3, paired with stock.

| A | Config | Job time vs stock | Throughput (jobs/s) | GPU + CPU hit rate |
|---|---|---|---|---|
| 8 | Stock + offload | −21.2% (−23.3% to −18.2%) | 0.515 | 75.8% |
| 8 | Pin + reorder + offload (T = 1) | −20.5% (−21.9% to −18.1%) | 0.512 | 76.1% |
| 12 | Stock + offload | −46.0% (−47.1% to −44.4%) | 0.600 | 74.5% |
| 12 | Pin + reorder + offload (T = 0.5) | −43.5% (−44.5% to −41.9%) | 0.570 | 75.2% |

**Finding.** Offload alone cut job time by 46.0% at A = 12, against 26.7% for the best pin config
without offload (fixed T = 2 + reorder, section 4), and adding pins on top made it slightly worse.

**Limits.** A 20 GiB cache holds every block this workload stores (16.47 GiB per run). Two loads.

Run doc: [`runs/overnight-1.md`](runs/overnight-1.md).

### 5b. Small CPU caches (2–16 GiB)

**Question.** When the CPU cache is too small to hold everything, do pins help again?

**Setup.** A = 12, offload 2, 4, 8 and 16 GiB, stock + offload and pin + reorder + offload (T = 2 s,
max-wait 5 s), pause seeds 1–3. The 20 GiB points come from overnight-1 (stock + offload) and
offload-aware-1 (pin).

| Offload (GiB) | Stock + offload: throughput | GPU + CPU hit | Pin + reorder + offload: throughput | Pin vs stock + offload, job time |
|---|---|---|---|---|
| 2 | 0.374 | 24.4% | 0.418 | −12.3% (−13.6% to −10.6%) |
| 4 | 0.568 | 69.4% | 0.506 | +10.6% (+7.1% to +14.8%) |
| 8 | 0.602 | 74.6% | 0.507 | +17.2% (+14.8% to +20.1%) |
| 16 | 0.602 | 74.6% | 0.515 | +15.4% (+13.6% to +16.4%) |
| 20 | 0.600 | 74.5% | 0.505 | +16.9% (+14.2% to +20.2%) |

Stock without offload: 0.332 jobs/s.

**Finding.** Pins beat offload alone only at 2 GiB (12.3% lower job time), where the CPU cache held
a fraction of the 46.56 GiB stored per run; from 4 GiB up, pins cost 10.6–17.2%.

![Throughput vs CPU offload size at A = 12 for stock, stock + offload, pin + reorder + offload, and adaptive + reorder + offload](plots/offload.png)

*At A = 12, stock + offload rises from 0.374 jobs/s at 2 GiB to 0.602 at 8 GiB; fixed T = 2 s pins
with reorder and offload are higher only at 2 GiB (0.418) and level off near 0.51. The
offload-aware adaptive (measured at 2 and 20 GiB only) gives 0.395 and 0.589. Stock without offload
is 0.332. 8B model, 1,024 KV blocks, pause seeds 1–3 (`offload-pressure.md`, `overnight-1.md`,
`offload-aware-1.md`).*

**Limits.** One load (A = 12) and one T. vLLM 0.31.0 has no CPU eviction counter, so CPU pressure is
inferred from stored bytes and hit rate. The 2 GiB stock + offload result moved between two runs of
the same config on different days (section 8).

Run doc: [`runs/offload-pressure.md`](runs/offload-pressure.md).

### 5c. High load

**Question.** At higher load, with a waiting line even with offload on, do pins on top of offload
help?

**Setup.** A = 16 and 24, offload 20 GiB, pin + reorder + offload with T = 2 and 4 s (max-wait 5 s),
pause seeds 1–3.

| A | Config | Job time (s) | Waiting mean | vs stock + offload, job time |
|---|---|---|---|---|
| 16 | Stock | 44.38 | 5.75 | – |
| 16 | Stock + offload | 23.18 | 4.33 | – |
| 16 | Pin + reorder + offload, T = 2 | 30.56 | 7.79 | +31.8% (+30.1% to +33.9%) |
| 16 | Pin + reorder + offload, T = 4 | 32.56 | 8.45 | +40.4% (+39.1% to +41.7%) |
| 24 | Stock | 65.72 | 12.47 | – |
| 24 | Stock + offload | 33.84 | 10.75 | – |
| 24 | Pin + reorder + offload, T = 2 | 47.59 | 14.96 | +40.6% (+38.2% to +42.4%) |
| 24 | Pin + reorder + offload, T = 4 | 49.31 | 15.08 | +45.7% (+43.3% to +48.8%) |

**Finding.** A waiting line does form with offload on (10.75 at A = 24), but pins made it longer and
raised job time by 31.8–45.7% over offload alone.

**Limits.** Fixed T only; adaptive was tested at high load in section 5e.

Run doc: [`runs/offload-highload.md`](runs/offload-highload.md).

### 5d. Long conversations

**Question.** With histories three times longer, reloads take longer; does that make pins worth it
on top of offload?

**Setup.** `configs/longctx.json`: 12–16 turns per job and tool outputs of 300–600 tokens, 48 jobs,
668 turns, final history mean 8,254 tokens (3.0× the default). A = 8, offload 20 GiB, pause seeds
1–3. `max_model_len` 16,368.

| Config | Job time (s) | vs stock | vs stock + offload | Waiting mean | GPU / GPU + CPU hit |
|---|---|---|---|---|---|
| Stock | 158.80 | – | – | 3.94 | 3.6% / 3.6% |
| Stock + offload | 67.76 | −57.3% | – | 2.94 | 5.1% / 87.8% |
| Pin + reorder + offload, T = 2 | 76.63 | −51.7% | +13.1% (+11.9% to +13.8%) | 3.68 | 23.2% / 88.1% |
| Adaptive + reorder + offload (auto) | 68.52 | −56.9% | +1.1% (+0.4% to +2.0%) | 3.01 | 11.0% / 87.9% |

**Finding.** Offload cut job time by 57.3%, and neither pin config beat offload alone on any seed.

**Limits.** One load (A = 8); a stock run takes 16.5 minutes, so higher A was not run. The longest
history is about 9,800 tokens, short of the 15k in section 6.

Run doc: [`runs/offload-longctx.md`](runs/offload-longctx.md).

### 5e. Offload-aware adaptive

**Question.** If the adaptive rule prices a lost block as a CPU reload, not a recompute, when a CPU
copy exists, does it stop over-pinning with offload on?

**Setup.** Fork branch `ttl-offload-aware`, `--kv-pin-benefit auto`, adaptive + reorder + offload
(max-wait 5 s), against stock + offload and fixed T = 2. A = 12 and 16 at 20 GiB, A = 12 at 2 GiB,
pause seeds 1–3. Predictions were written before the runs.

| Offload, A | Adaptive vs stock + offload, job time | Adaptive vs T = 2, job time | Pins created of 192 |
|---|---|---|---|
| 20 GiB, A = 12 | +2.2% (+1.5% to +3.0%) | −12.5% | 53 |
| 20 GiB, A = 16 | −1.0% (−1.3% to −0.5%) | −24.6% | 21 |
| 2 GiB, A = 12 | −5.2% (−6.4% to −4.3%) | not run | 45 |

**Finding.** The new rule brought adaptive to within 2.2% of offload alone at 20 GiB and 5.2% ahead
of it at 2 GiB, but it still does not clearly beat offload alone.

**Limits.** Of the five predicted points, three held in part and two did not (`offload-aware-1.md`).
At 2 GiB, fixed T = 2 + reorder + offload from section 5b was faster (26.16 s vs 28.01 s), but those
runs were on another day and are not paired.

Run doc: [`runs/offload-aware-1.md`](runs/offload-aware-1.md); plan and predictions:
[`offload-aware-plan.md`](offload-aware-plan.md).

## 6. Reload benchmark

**Question.** How much faster is copying a history back from the CPU than recomputing it?

**Setup.** Stock vLLM with 20 GiB offload, `max_model_len` 16,368. For each history length, five
repeats of: a cold prompt, the same prompt again (GPU hit), 28,000 tokens of unrelated filler to push
it out of the GPU, then the prompt a third time (CPU reload, checked against the offload load
counter). One output token per request.

| History (tokens) | GPU hit (ms) | CPU reload (ms) | Cold (ms) | Reload GiB/s | Recompute tokens/s |
|---|---|---|---|---|---|
| 1,025 | 18.1 | 26.9 | 212 | 22.3 | 4,843 |
| 4,096 | 31.3 | 51.8 | 849 | 22.1 | 4,822 |
| 15,399 | 54.0 | 141.1 | 3,867 | 23.1 | 3,982 |

Medians of 5 repeats; all 15 reloads moved the load counter.

**Finding.** A CPU reload of a 15,399-token history took 141 ms against 3,867 ms to recompute it, 27
times faster, which is why pins that hold GPU memory rarely pay once offload is on.

![Time to first token vs history length for a GPU hit, a CPU reload and a cold prefill](plots/reload.png)

*Reloading from the CPU takes 27–141 ms for 1,025 to 15,399 tokens of history, against 212–3,867 ms
to recompute, 8 to 27 times faster; a GPU hit takes 18–54 ms. Stock vLLM 0.31.0, 8B model, 20 GiB
offload, median of 5 repeats; the min–max bars are smaller than the markers (`reload-bench.md`).*

**Limits.** One request at a time on an idle server; under load, copies share PCIe and compute with
other work. One model and GPU.

Run doc: [`runs/reload-bench.md`](runs/reload-bench.md).

## 7. Routing

### 7a. Simulation

**Question.** With several vLLM instances, does routing by how long a job's pin has left beat
routing that ignores it?

**Setup.** CPU simulation (`kvlease/sim/router_sim.py`) of 2, 4 and 8 instances, pauses of 1.47, 5
and 10 s, with and without offload, 10 repetitions per cell. Bar set before the sweep: job time at
least 2% lower with a 95% interval that excludes 0.

| Result | Value |
|---|---|
| Cells reaching the bar | 0 of 324 |
| Main setting, TTL-aware vs same score without TTL | −0.5% to +0.2% job time |
| Nearest miss | 1.6% ± 0.3% lower (8B speed, 8 instances, 1.47 s pauses, 8 agents each, offload) |
| Turns routed differently, main setting | 0.9% on average, 7% at most |
| Simulator vs lab, one instance | job time within 6.2% in 13 configs |

**Finding.** Remaining pin TTL never helped routing by the 2% bar, so the fork endpoint for it was
not built.

**Limits.** Simulation only for more than one instance; the simulator's offload hit rates ran 2 to 5
points above the lab's. The sim results were not rechecked here (section 8).

Run doc: [`router-sim.md`](router-sim.md); related work: [`related-work.md`](related-work.md).

### 7b. Real check

**Question.** On real servers, how much does session-sticky routing beat round-robin?

**Setup.** Two stock vLLM servers with Llama 3.2 3B AWQ on one GPU, 1,024 blocks each, routing in
the client. 96 jobs, A = 16 and 24 in total, pause seeds 1–3; no pins, reorder or offload.

| A | Round-robin job time (s) | Sticky job time (s) | Round-robin vs sticky, per seed | Hit rate, round-robin / sticky |
|---|---|---|---|---|
| 16 | 23.92 | 19.54 | +22.8%, +21.1%, +23.2% | 22.6% / 49.4% |
| 24 | 35.64 | 35.13 | +0.6%, +3.4%, +0.4% | 11.0% / 8.6% |

**Finding.** Sticky routing cut job time by about 18% at A = 16 (round-robin 21.1–23.2% higher), and
the gap nearly closed at A = 24, where both hit rates fell to around 10%.

**Limits.** Two servers sharing one GPU, a 3B model and only the two simplest policies; TTL-aware
routing was not run on real servers.

Run doc: [`runs/router-check-1.md`](runs/router-check-1.md); plan: [`router-check-plan.md`](router-check-plan.md).

## 8. Number check and disagreements

Every table above was recomputed from the raw run files (the `results/*.jsonl` files on the lab,
summarised with `kvlease.bench.metrics.summarize`) and matched its run doc to the precision shown,
except for the items below. The router simulation (7a) was not rerun; its numbers are copied from
`router-sim.md`.

1. **Best fixed T: sweep 2 and overnight-1 disagree.** Sweep 2 (pin only) picked T = 1 at A = 8 and
   T = 0.5 at A = 12 and 16; there T = 2 cut throughput at A = 12 by 31.3% (0.233 vs 0.339 jobs/s).
   In overnight-1, with reorder on, fixed T = 2 beat those picks at every A from 8 up: job time
   −10.6% vs −7.5% at A = 8, −26.7% vs −15.2% at A = 12 and −28.4% vs −16.8% at A = 16. At A = 6, T = 4
   was slightly better (−4.9% vs −4.1%). The runs differ in reorder (off vs on), pauses (workload
   seed 1's own vs pause seeds 1–3) and fork commit (`4549467` vs `139152b`). The "best fixed +
   reorder" rows in overnight-1 and section 4 use sweep 2's pick and are not the best fixed T
   measured.
2. **Stock + offload hit rate at A = 12, 20 GiB.** The raw mean is 74.55%. overnight-1's paired
   table gives 74.5% (7.4% + 67.1 pp), offload-pressure gives 74.6% for the same runs, and
   overnight-1's one-run offload check gives 74.6%. Rounding only.
3. **T = 2 + reorder + offload at A = 16.** The raw mean job time is 30.56 s, +31.8% vs stock +
   offload. offload-highload gives 23.18 + 7.37 = 30.55 s; offload-aware-plan quotes 30.55 s and
   "+32%". Rounding only. offload-aware-1's own T = 2 runs gave 30.45 s.
4. **Stock + offload at 2 GiB, A = 12, run twice.** offload-pressure: 0.374 jobs/s, 24.4% GPU + CPU
   hit, 29.83 s. offload-aware-1 (same config, another day): 0.378, 26.0%, 29.53 s.
5. **Reload speed.** The offload-aware plan assumed 1.15e-5 s/token. The reload benchmark measured
   5.28e-6 to 5.51e-6 s/token (load seconds / CPU hit tokens, one request at a time). The sweeps'
   counters give 4.90e-6 to 4.95e-6 (offload-aware-1) and 4.93e-6 to 5.10e-6 (offload-longctx),
   computed as load seconds / load bytes × 131,072. The two measures differ by about 10%.
6. **Stock at A = 12 differs between sweeps.** 0.339 jobs/s and 33.40 s in m3-sweep-1 (workload
   seed 1's pauses), 0.332 and 33.74 s in overnight-1, 0.334 and 33.58 s in ablation-1 (pause seeds
   1–3). Every comparison above is paired within one doc.
7. **Predictions that missed.** Router check: round-robin's A = 16 gap was above the predicted 9–22%
   in two seeds, the A = 24 gap below the predicted 1–7% in two seeds, and measured speed was below
   the plan's half-speed estimate in all four cells (`router-check-1.md`). Offload-aware adaptive:
   predicted points 2 (15–20% faster than T = 2) and 5 (reload speed) did not hold, and points 1, 3
   and 4 held in part (`offload-aware-1.md`). The simulator predicted stock + offload at 17.23 s
   (A = 12); the lab measured 18.23 s. Queueing term: the predicted job time between term off and
   T = 2 + reorder held at A = 16 but not at A = 12, where term on beat both; the predicted rise in
   pins over 73 and 30 of 192 held at both loads (`adaptive-queue-1.md`).

## 9. Setup and how to reproduce

| | |
|---|---|
| GPU | 1x NVIDIA RTX 4070 Ti, 12 GB, driver 580.178.04 (shared lab machine) |
| Software | vLLM 0.31.0, torch 2.13.0+cu130, nvcc 13.0.88, FlashInfer 0.7.0.post1, Python 3.10.12 |
| Models | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (all single-server runs); `casperhansen/llama-3.2-3b-instruct-awq` (router check) |
| KV cache | `--num-gpu-blocks-override 1024`: 1,024 blocks of 16 tokens (16,384 tokens), 131,072 bytes per token on the 8B; `--gpu-memory-utilization 0.85` (0.45 per server for the 3B pair) |
| Server command | `vllm serve <model> --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 8192 --num-gpu-blocks-override 1024`, env `VLLM_SERVER_DEV_MODE=1`; `--max-model-len 16368` for sections 5d and 6 |
| Fork | `sarvesh-halbe/vllm-kvlease`, v0.31.0 plus our changes, installed editable with `VLLM_USE_PRECOMPILED=1` (kernels identical to stock): `ttl-pin` at `c100caf` (sweep 1), `4549467` (sweep 2), `d871657` (ablation); `ttl-adaptive` at `139152b` (overnight-1, 5b, 5c, 5d T = 2); `ttl-offload-aware` at `bb3a36c` (5e, 5d adaptive); `ttl-queue-term` at `446e245` (4a) |
| Workload | closed loop, 48 jobs from workload seed 1: 4–6 turns (240 turns, 192 pinnable), first input 1,041–1,723 tokens, tool output 100–380, output 41–119, exponential tool pauses with mean 1.47 s; 5d uses `configs/longctx.json` (12–16 turns, 668 turns) |
| Seeds | sections 1–2: workload seed 1's own pauses, three runs with fresh filler text; from section 3 on: pause seeds 1, 2, 3 (`--pause-seed`), paired across configs; adaptive warm-ups on pause seed 4; router simulation seeds 100–109 |
| Run order | prefix cache (and CPU copy) reset before every run; one unmeasured A = 8 warm-up after each server start; adaptive configs restart the server before each measured run |

Commands, from the repo root on the GPU machine (the venv of the config's `venv` key runs the
server; stock configs use the active venv):

```bash
pip install -e .[plots]
# start a server from a run config (stock, or the fork via its "venv" key), then one run
python -m kvlease.bench.serve configs/runs/llama8b-awq-1024.json
python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents 12 --workload-seed 1 \
  --pause-seed 1 --out results/stock-a12-p1.jsonl
python -m kvlease.bench.serve configs/runs/llama8b-awq-1024.json --stop

# the other configs used here
ls configs/runs/   # e.g. llama8b-awq-1024-ttl2-reorder-mw5-offload20.json

# long conversations (5d): add --like configs/longctx.json and use the -ml16k configs
# reload benchmark (6)
python -m kvlease.bench.reload_bench --lengths 1024 4096 15360 --repeats 5 --out results/reload-bench.jsonl
# two servers and client routing (7b)
python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json
# router simulation (7a), CPU only
python -m kvlease.sim.sweep --help

# the five figures, from a directory holding the raw run files
python -m kvlease.bench.plot_results --results results --out docs/plots
```

Each run doc lists its exact script, order and file names. The fork repository is private.
