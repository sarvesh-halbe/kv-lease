# Router simulation: does remaining pin TTL help routing?

Date: 2026-12-21. CPU simulation only; nothing here ran on a GPU.
Code: `kvlease/sim/router_sim.py`, `kvlease/sim/sweep.py`, `tests/test_router_sim.py`.

## Verdict

**No. Ours does not beat ours-without-TTL anywhere we looked.** Of the 324 cells (54 cells in
each of 6 settings; 36 are repeats, because T is 2 s anyway at 1.47 s pauses), none reaches the bar set before the first sweep: job completion time (JCT)
at least 2% lower, with a 95% confidence interval that excludes 0. In the main setting the
difference is between -0.5% and +0.2% in every cell. By the rule agreed for this step, we drop
remaining pin TTL as a routing contribution and do not build the fork endpoint for it.

The nearest miss is 1.6% ± 0.3% lower JCT, at 8B speed with 8 instances, 1.47 s pauses, 8 agents per
instance and offload.

Why TTL adds nothing:

- **The choice rarely changes.** In the main setting the two scores pick a different instance for
  0.9% of turns on average (7% at most).
- **The engine gives pins up by itself.** Once nothing is running, the fork releases pins for a
  waiting request. The score therefore caps the expected wait at the end of the running turns,
  which usually comes before the pins expire.
- **Changing more choices does not help.** Without that cap, TTL changes up to 27% of choices, and
  JCT is at best 0.5% lower and at worst 2.8% higher.

Second result: **the score itself is not a clear win over session-sticky.** Averaged over 2, 4
and 8 instances in the main setting:

- Without offload it is about even at 1.47 s pauses (-0.2% to +0.3%) and up to 2.6% better at
  5 and 10 s.
- With offload it is up to 4.3% worse, and at best 0.9% better. A likely reason is that a moved job
  leaves its CPU copy behind; we did not test that separately.
- Round-robin is the worst on average at every load and pause, by up to 23%.

## Decision rule

Written in `sweep.py` before the first sweep: ours beats ours-no-ttl in a cell if the paired JCT
difference has a 95% confidence interval that excludes 0 and is at least 2% in size. With this many
cells, some small "significant" differences are expected by chance; no correction is applied.

## Does the simulator match the lab?

Timing was fitted on one run (8B, stock, A = 12, pause seed 1). The simulator was then compared
with the `overnight-1` averages (8B, one instance, pause seeds 1 to 3) and nothing was adjusted
afterwards. The fitted run used the same settings as the stock A = 12 row, so that row is not an independent check.

| Config | A | Hit rate, sim / lab | JCT (s), sim / lab | Throughput (jobs/s), sim / lab |
|---|---|---|---|---|
| Stock | 6 | 70.2% / 70.6% | 14.51 / 13.69 | 0.398 / 0.423 |
| Stock | 8 | 46.0% / 48.6% | 18.99 / 18.23 | 0.396 / 0.412 |
| Stock | 12 | 10.3% / 7.4% | 33.67 / 33.74 | 0.334 / 0.332 |
| Stock | 16 | 8.7% / 5.7% | 44.20 / 44.38 | 0.330 / 0.331 |
| Fixed T = 2 + reorder | 6 | 75.6% / 75.5% | 13.93 / 13.12 | 0.415 / 0.440 |
| Fixed T = 2 + reorder | 8 | 66.2% / 65.3% | 16.95 / 16.29 | 0.442 / 0.458 |
| Fixed T = 2 + reorder | 12 | 57.0% / 57.4% | 25.81 / 24.75 | 0.420 / 0.441 |
| Fixed T = 2 + reorder | 16 | 57.9% / 58.8% | 33.00 / 31.76 | 0.419 / 0.441 |
| Fixed T = 0.5 + reorder | 12 | 35.8% / 34.8% | 29.09 / 28.60 | 0.378 / 0.385 |
| Fixed T = 0.5 + reorder | 16 | 33.8% / 32.8% | 37.34 / 36.92 | 0.380 / 0.385 |
| Stock + offload | 8 | 78.1% / 75.8% | 14.54 / 14.36 | 0.509 / 0.515 |
| Stock + offload | 12 | 79.8% / 74.5% | 17.23 / 18.23 | 0.631 / 0.600 |
| T = 0.5 + reorder + offload | 12 | 79.7% / 75.2% | 18.74 / 19.08 | 0.576 / 0.569 |

JCT is within 6.2% in every row, and the configs rank the same way at each load. Offload hit rates
run 2 to 5 points high. Multi-instance behaviour and the 3B model's speed have no lab data to check against.

## Setup

- 2, 4 and 8 instances; mean tool pauses of 1.47, 5 and 10 s; with and without CPU offload.
- 8, 12 and 24 agents per instance, 48 jobs per instance. 24 was added to give tight memory at
  long pauses, where most agents are away.
- 10 repetitions per cell, each with its own jobs and pauses (seeds 100 to 109). All policies see
  the same ones. Pause seeds 1 to 3 were used only for the lab comparison above.

| Setting | Policies | What changes |
|---|---|---|
| main | all 4 | 1,024 blocks, 3B speed, TTL scaled with the pause |
| 1,500 blocks | all 4 | the spare ~2 GB of VRAM used as KV cache |
| T = 2 s | ours, ours-no-ttl | TTL stays 2 s at every pause |
| 8B speed | ours, ours-no-ttl | measured 8B timing, so recompute costs 2.5 times more |
| no wait cap | ours, ours-no-ttl | the router no longer assumes pins are dropped once nothing runs |
| no wait cap, T = 2 s | ours, ours-no-ttl | both |

The two "no wait cap" settings were added after seeing the first results, because the cap could
have hidden a TTL effect.

An earlier 20-repetition sweep was thrown away: computing the score released expired pins, so
asking the router changed the engine. A test now covers this, and the numbers here are from after
the fix.

### Policies

1. **round-robin**: each turn goes to the next instance.
2. **sticky**: a job's first turn goes to the instance with the fewest unfinished jobs; the job stays.
3. **ours**: the highest `saved - wait`, in seconds.
   - `saved` = prefill time for the cached tokens (GPU and CPU) minus the time to load the CPU ones.
     Unpinned GPU blocks that the queue ahead would evict are not counted.
   - `wait` = prefill already queued ahead, plus the time until enough blocks are free, from the
     expected end of running turns and the **remaining TTL of each pin**.
4. **ours-no-ttl**: the same, but every existing pin is assumed to have half the TTL left. It still
   knows which jobs are pinned and how much memory pins hold, so the only thing it lacks is the
   remaining lifetime.

Ties (within 1 ms) go to the job's current instance, then to the one with the fewest unfinished jobs.

## Assumptions

Engine:

- One step takes 15.07 ms, plus 0.014 ms per running request, plus 0.194 ms per prefill token
  (least-squares fit, R² = 0.98, 8B on the 4070 Ti).
- **The 3B model takes 0.4 times as long** for both, from its share of the 8B's weights. Not
  measured. The "8B speed" setting checks how much this matters.
- Every instance has its own GPU. Two instances sharing our one card would slow each other down;
  that is not modelled.
- A step handles at most 2,048 tokens (vLLM's default). A prompt's blocks are all taken at admission.
- Cached blocks are evicted from the job unused for longest, last blocks first. Jobs share nothing
  but the 32-token system prompt, which is always a hit and takes no memory of its own.
- If memory runs out while decoding, the engine drops the pin that expires first, then preempts the
  newest running request. No new request is admitted in a step that preempts.
- KV-event delays, tokenizing, HTTP and tool-side costs are zero.

Pins and queue (same for all policies):

- Pins and `--kv-reorder` are on: pinned jobs first, then the oldest job. Max-wait is off.
- The TTL is 1.36 times the mean pause (2 s at 1.47 s, 6.8 s at 5 s, 13.6 s at 10 s), so the chance
  that an agent returns in time stays 74%.
- An expired pin is kept if its job's next turn is already waiting, as in the fork. New requests get
  pinned memory only when nothing is running.
- Once a turn is admitted, its job's old pin is gone. In the fork it stays until the turn ends.
- A job's age is counted from its start anywhere, not from its first turn on that instance.

CPU offload:

- Each instance has its own 10 GiB (5,851 blocks at 1.75 MiB). Another instance cannot read it.
- Storing is free and instant. Loading runs at 10 GB/s, one request at a time, without slowing the
  GPU. The 10 GB/s is a guess, not measured.

Router:

- It sees every instance's exact state with no delay. Real snapshots are older, which would only
  make remaining TTL less useful.
- It does not know output lengths or pause lengths. It assumes 80 output tokens per turn, the
  middle of the workload's range.
- It knows the true step, prefill and load costs, and whether a turn is a job's last.
- When a job moves, the old instance's pin is released at once, for every policy.

Workload:

- Our harness's generator: 4 to 6 turns, 1,041 to 1,723 first-input tokens, 100 to 380 tool-output
  tokens, 41 to 119 output tokens, plus 46 and 14 template tokens (measured).
- Pauses are exponential. Agents are closed loop: each takes the next job when one finishes.

## What this does not show

- The result is for this fork's rules. If an engine never gave up pins early, remaining TTL would
  set real waiting times and could matter more.
- Pauses are memoryless, prompts are short, and all instances are identical. Longer contexts, real
  tool traces and mixed hardware were not tried.
- Only this score was tested. A different way of using TTL could do better.

## Result counts

| Setting | No difference | Better, under 2% | Better, 2% or more | Worse, under 2% | Worse, 2% or more | Range of JCT difference |
|---|---|---|---|---|---|---|
| main | 52 | 2 | 0 | 0 | 0 | -0.5% to +0.2% |
| 1,500 blocks | 49 | 5 | 0 | 0 | 0 | -0.7% to +0.2% |
| T = 2 s | 51 | 3 | 0 | 0 | 0 | -0.5% to +0.3% |
| 8B speed | 51 | 3 | 0 | 0 | 0 | -1.6% to +1.1% |
| no wait cap | 37 | 4 | 0 | 11 | 2 | -0.5% to +2.8% |
| no wait cap, T = 2 s | 41 | 10 | 0 | 3 | 0 | -0.5% to +1.0% |

## Tables

Values are means over 10 repetitions, in the order **round-robin / sticky / ours / ours-no-ttl**.
Prefill is tokens computed per turn, including recompute after preemption. Moves are turns sent to
a different instance from the job's previous turn. The JCT column compares ours with ours-no-ttl;
negative means TTL helped, and ± is the 95% interval. Settings with two policies show ours /
ours-no-ttl.

To remake them: `python -m kvlease.sim.sweep` (about 3 minutes on 10 cores).

### main

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 10.7 / 9.5 / 9.5 / 9.5 | 1.30 / 1.45 / 1.45 / 1.45 | 1407 / 714 / 755 / 742 | 40% / 0% / 5% / 5% | +0.2% ± 0.4% | no difference |
| no | 2 | 1.47 | 12 | 14.5 / 12.8 / 12.8 / 12.8 | 1.39 / 1.57 / 1.56 / 1.55 | 1468 / 948 / 965 / 973 | 39% / 0% / 12% / 12% | -0.2% ± 0.9% | no difference |
| no | 2 | 1.47 | 24 | 25.2 / 22.3 / 22.3 / 22.3 | 1.37 / 1.54 / 1.55 / 1.53 | 1469 / 957 / 971 / 962 | 39% / 0% / 12% / 11% | +0.1% ± 0.6% | no difference |
| no | 2 | 5 | 8 | 23.4 / 22.9 / 22.9 / 22.9 | 0.57 / 0.58 / 0.58 / 0.58 | 1398 / 696 / 719 / 718 | 41% / 0% / 3% / 3% | +0.0% ± 0.0% | no difference |
| no | 2 | 5 | 12 | 25.5 / 24.7 / 24.3 / 24.3 | 0.72 / 0.74 / 0.75 / 0.75 | 1543 / 1052 / 1092 / 1103 | 40% / 0% / 15% / 14% | -0.1% ± 0.4% | no difference |
| no | 2 | 5 | 24 | 41.5 / 38.9 / 39.0 / 39.0 | 0.75 / 0.80 / 0.81 / 0.81 | 1602 / 1197 / 1208 / 1208 | 39% / 0% / 18% / 18% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 8 | 42.9 / 42.6 / 42.6 / 42.6 | 0.31 / 0.31 / 0.31 / 0.31 | 1381 / 700 / 713 / 713 | 40% / 0% / 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 12 | 43.6 / 43.5 / 43.2 / 43.2 | 0.41 / 0.41 / 0.41 / 0.41 | 1595 / 1062 / 1102 / 1104 | 42% / 0% / 11% / 12% | -0.0% ± 0.0% | no difference |
| no | 2 | 10 | 24 | 53.5 / 52.1 / 51.0 / 51.0 | 0.55 / 0.56 / 0.57 / 0.57 | 1729 / 1435 / 1457 / 1457 | 39% / 0% / 24% / 24% | +0.0% ± 0.0% | no difference |
| no | 4 | 1.47 | 8 | 11.3 / 9.4 / 9.3 / 9.4 | 2.53 / 2.99 / 3.01 / 2.99 | 1747 / 708 / 778 / 790 | 60% / 0% / 8% / 8% | -0.2% ± 0.2% | no difference |
| no | 4 | 1.47 | 12 | 15.3 / 12.7 / 12.7 / 12.7 | 2.66 / 3.19 / 3.18 / 3.18 | 1776 / 942 / 995 / 992 | 60% / 0% / 19% / 19% | -0.1% ± 0.5% | no difference |
| no | 4 | 1.47 | 24 | 26.8 / 22.3 / 22.3 / 22.3 | 2.63 / 3.14 / 3.16 / 3.19 | 1776 / 958 / 996 / 999 | 60% / 0% / 18% / 18% | +0.0% ± 0.5% | no difference |
| no | 4 | 5 | 8 | 23.2 / 22.5 / 22.5 / 22.5 | 1.18 / 1.20 / 1.21 / 1.21 | 1718 / 709 / 741 / 737 | 59% / 0% / 3% / 3% | +0.0% ± 0.1% | no difference |
| no | 4 | 5 | 12 | 25.4 / 24.3 / 23.6 / 23.7 | 1.50 / 1.55 / 1.59 / 1.59 | 1818 / 1040 / 1157 / 1150 | 60% / 0% / 24% / 24% | -0.3% ± 0.2% | better, under 2% |
| no | 4 | 5 | 24 | 42.0 / 38.5 / 38.3 / 38.3 | 1.54 / 1.67 / 1.73 / 1.70 | 1826 / 1187 / 1214 / 1211 | 60% / 0% / 26% / 26% | -0.0% ± 0.1% | no difference |
| no | 4 | 10 | 8 | 42.2 / 41.8 / 41.8 / 41.8 | 0.64 / 0.64 / 0.64 / 0.64 | 1732 / 703 / 718 / 717 | 60% / 0% / 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 42.8 / 42.7 / 42.3 / 42.3 | 0.86 / 0.86 / 0.87 / 0.87 | 1825 / 1054 / 1113 / 1117 | 60% / 0% / 16% / 16% | -0.0% ± 0.0% | no difference |
| no | 4 | 10 | 24 | 53.9 / 51.4 / 50.2 / 50.2 | 1.10 / 1.15 / 1.17 / 1.17 | 1904 / 1413 / 1456 / 1456 | 60% / 0% / 34% / 34% | -0.0% ± 0.0% | no difference |
| no | 8 | 1.47 | 8 | 11.7 / 9.5 / 9.5 / 9.5 | 4.71 / 5.72 / 5.73 / 5.73 | 1911 / 717 / 810 / 808 | 69% / 0% / 10% / 10% | +0.0% ± 0.3% | no difference |
| no | 8 | 1.47 | 12 | 16.0 / 12.9 / 12.9 / 13.0 | 4.99 / 6.04 / 6.03 / 6.03 | 1937 / 947 / 1032 / 1036 | 70% / 0% / 23% / 23% | -0.2% ± 0.4% | no difference |
| no | 8 | 1.47 | 24 | 28.0 / 22.5 / 22.6 / 22.6 | 4.95 / 6.01 / 6.00 / 6.02 | 1940 / 961 / 1003 / 1004 | 70% / 0% / 21% / 21% | -0.0% ± 0.3% | no difference |
| no | 8 | 5 | 8 | 23.6 / 22.9 / 22.9 / 22.9 | 2.22 / 2.28 / 2.28 / 2.28 | 1913 / 715 / 739 / 739 | 70% / 0% / 3% / 3% | +0.0% ± 0.0% | no difference |
| no | 8 | 5 | 12 | 26.2 / 24.7 / 23.8 / 23.9 | 2.73 / 2.89 / 2.97 / 2.97 | 1958 / 1054 / 1193 / 1201 | 70% / 0% / 28% / 28% | -0.1% ± 0.2% | no difference |
| no | 8 | 5 | 24 | 43.3 / 39.0 / 38.9 / 38.9 | 2.84 / 3.13 / 3.09 / 3.15 | 1965 / 1196 / 1238 / 1232 | 70% / 0% / 31% / 30% | -0.0% ± 0.3% | no difference |
| no | 8 | 10 | 8 | 43.0 / 42.6 / 42.5 / 42.5 | 1.21 / 1.22 / 1.22 / 1.22 | 1908 / 711 / 725 / 726 | 70% / 0% / 2% / 2% | -0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 43.5 / 43.4 / 43.0 / 43.0 | 1.60 / 1.60 / 1.61 / 1.61 | 1962 / 1063 / 1133 / 1133 | 70% / 0% / 18% / 18% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 24 | 54.6 / 52.1 / 51.1 / 51.1 | 2.01 / 2.13 / 2.16 / 2.16 | 1994 / 1428 / 1473 / 1473 | 70% / 0% / 39% / 39% | +0.0% ± 0.0% | no difference |
| yes | 2 | 1.47 | 8 | 9.8 / 9.1 / 9.1 / 9.2 | 1.39 / 1.50 / 1.50 / 1.49 | 908 / 490 / 557 / 567 | 41% / 0% / 4% / 4% | -0.3% ± 0.5% | no difference |
| yes | 2 | 1.47 | 12 | 12.8 / 11.6 / 11.9 / 11.9 | 1.52 / 1.70 / 1.67 / 1.65 | 909 / 490 / 636 / 628 | 40% / 0% / 10% / 9% | -0.2% ± 1.3% | no difference |
| yes | 2 | 1.47 | 24 | 22.4 / 20.2 / 20.6 / 20.7 | 1.57 / 1.68 / 1.69 / 1.64 | 953 / 490 / 603 / 608 | 41% / 0% / 7% / 7% | -0.3% ± 0.4% | no difference |
| yes | 2 | 5 | 8 | 23.1 / 22.7 / 22.7 / 22.7 | 0.58 / 0.58 / 0.58 / 0.58 | 912 / 490 / 519 / 520 | 41% / 0% / 2% / 2% | -0.0% ± 0.0% | no difference |
| yes | 2 | 5 | 12 | 24.4 / 23.8 / 23.8 / 23.8 | 0.75 / 0.76 / 0.76 / 0.77 | 914 / 490 / 663 / 660 | 38% / 0% / 12% / 12% | +0.2% ± 0.4% | no difference |
| yes | 2 | 5 | 24 | 38.7 / 36.1 / 36.9 / 36.9 | 0.82 / 0.87 / 0.84 / 0.84 | 988 / 492 / 669 / 669 | 41% / 0% / 12% / 12% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 8 | 42.7 / 42.5 / 42.5 / 42.5 | 0.31 / 0.31 / 0.31 / 0.31 | 908 / 490 / 508 / 510 | 41% / 0% / 1% / 1% | -0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 12 | 43.2 / 43.1 / 42.9 / 42.9 | 0.41 / 0.41 / 0.42 / 0.42 | 932 / 490 / 645 / 644 | 40% / 0% / 9% / 9% | -0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 24 | 50.6 / 48.6 / 48.8 / 48.8 | 0.57 / 0.59 / 0.59 / 0.59 | 1082 / 508 / 775 / 775 | 42% / 0% / 17% / 17% | +0.0% ± 0.0% | no difference |
| yes | 4 | 1.47 | 8 | 10.5 / 9.0 / 9.1 / 9.1 | 2.68 / 3.10 / 3.09 / 3.09 | 1348 / 489 / 596 / 605 | 60% / 0% / 6% / 6% | -0.1% ± 0.3% | no difference |
| yes | 4 | 1.47 | 12 | 14.1 / 11.5 / 12.0 / 12.0 | 2.87 / 3.51 / 3.33 / 3.33 | 1346 / 489 / 728 / 734 | 60% / 0% / 15% / 15% | -0.2% ± 0.5% | no difference |
| yes | 4 | 1.47 | 24 | 25.2 / 20.1 / 20.9 / 21.0 | 2.80 / 3.51 / 3.36 / 3.32 | 1440 / 489 / 710 / 718 | 60% / 0% / 13% / 14% | -0.5% ± 0.4% | better, under 2% |
| yes | 4 | 5 | 8 | 22.9 / 22.4 / 22.4 / 22.4 | 1.19 / 1.21 / 1.21 / 1.21 | 1340 / 489 / 534 / 533 | 59% / 0% / 2% / 2% | +0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 12 | 24.8 / 23.5 / 23.3 / 23.3 | 1.51 / 1.60 / 1.61 / 1.61 | 1388 / 489 / 797 / 802 | 60% / 0% / 19% / 19% | +0.2% ± 0.2% | no difference |
| yes | 4 | 5 | 24 | 40.6 / 35.5 / 36.6 / 36.7 | 1.60 / 1.79 / 1.77 / 1.77 | 1473 / 490 / 809 / 812 | 60% / 0% / 20% / 20% | -0.1% ± 0.3% | no difference |
| yes | 4 | 10 | 8 | 42.1 / 41.7 / 41.7 / 41.7 | 0.64 / 0.64 / 0.64 / 0.64 | 1346 / 489 / 518 / 518 | 60% / 0% / 1% / 1% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 42.5 / 42.3 / 42.1 / 42.1 | 0.86 / 0.87 / 0.87 / 0.87 | 1417 / 489 / 706 / 712 | 60% / 0% / 13% / 13% | -0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 24 | 52.1 / 48.0 / 48.2 / 48.2 | 1.12 / 1.21 / 1.21 / 1.21 | 1532 / 503 / 935 / 935 | 60% / 0% / 25% / 25% | +0.0% ± 0.0% | no difference |
| yes | 8 | 1.47 | 8 | 11.2 / 9.2 / 9.2 / 9.2 | 4.92 / 5.91 / 5.87 / 5.87 | 1675 / 490 / 619 / 632 | 70% / 0% / 7% / 8% | -0.1% ± 0.2% | no difference |
| yes | 8 | 1.47 | 12 | 15.2 / 11.7 / 12.4 / 12.4 | 5.15 / 6.54 / 6.17 / 6.26 | 1680 / 490 / 816 / 825 | 70% / 0% / 19% / 20% | -0.1% ± 0.4% | no difference |
| yes | 8 | 1.47 | 24 | 27.0 / 20.3 / 21.5 / 21.5 | 5.16 / 6.63 / 6.21 / 6.26 | 1749 / 490 / 782 / 788 | 70% / 0% / 17% / 17% | -0.2% ± 0.3% | no difference |
| yes | 8 | 5 | 8 | 23.5 / 22.7 / 22.7 / 22.7 | 2.24 / 2.29 / 2.30 / 2.30 | 1679 / 490 / 539 / 540 | 70% / 0% / 2% / 3% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 12 | 25.7 / 24.0 / 23.6 / 23.6 | 2.80 / 2.95 / 2.98 / 2.99 | 1714 / 490 / 898 / 897 | 70% / 0% / 25% / 24% | +0.0% ± 0.1% | no difference |
| yes | 8 | 5 | 24 | 42.7 / 36.0 / 37.6 / 37.6 | 2.84 / 3.27 / 3.14 / 3.17 | 1774 / 490 / 893 / 896 | 70% / 0% / 24% / 24% | +0.0% ± 0.3% | no difference |
| yes | 8 | 10 | 8 | 42.9 / 42.4 / 42.4 / 42.4 | 1.21 / 1.22 / 1.22 / 1.22 | 1686 / 490 / 515 / 518 | 70% / 0% / 1% / 1% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 43.3 / 43.0 / 42.8 / 42.8 | 1.60 / 1.61 / 1.62 / 1.62 | 1725 / 490 / 730 / 730 | 70% / 0% / 14% / 14% | +0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 24 | 53.8 / 48.6 / 49.3 / 49.3 | 2.06 / 2.20 / 2.20 / 2.20 | 1809 / 506 / 1042 / 1043 | 70% / 0% / 31% / 31% | +0.0% ± 0.0% | no difference |

### 1,500 blocks

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 10.1 / 9.0 / 9.0 / 9.0 | 1.37 / 1.51 / 1.52 / 1.52 | 1212 / 526 / 523 / 523 | 41% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 2 | 1.47 | 12 | 12.1 / 10.1 / 10.1 / 10.1 | 1.66 / 1.90 / 1.92 / 1.91 | 1421 / 727 / 744 / 742 | 40% / 0% / 5% / 5% | -0.2% ± 0.5% | no difference |
| no | 2 | 1.47 | 24 | 20.7 / 17.6 / 17.5 / 17.6 | 1.68 / 1.93 / 1.96 / 1.98 | 1461 / 903 / 914 / 922 | 40% / 0% / 10% / 10% | -0.2% ± 0.5% | no difference |
| no | 2 | 5 | 8 | 23.2 / 22.7 / 22.7 / 22.7 | 0.57 / 0.58 / 0.58 / 0.58 | 1216 / 541 / 537 / 537 | 41% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 2 | 5 | 12 | 24.0 / 23.2 / 23.2 / 23.2 | 0.76 / 0.78 / 0.78 / 0.78 | 1393 / 707 / 715 / 715 | 40% / 0% / 2% / 2% | -0.0% ± 0.0% | no difference |
| no | 2 | 5 | 24 | 34.9 / 32.1 / 32.1 / 32.1 | 0.87 / 0.93 / 0.93 / 0.93 | 1511 / 992 / 1018 / 1013 | 40% / 0% / 13% / 13% | -0.0% ± 0.3% | no difference |
| no | 2 | 10 | 8 | 42.8 / 42.5 / 42.5 / 42.5 | 0.31 / 0.31 / 0.31 / 0.31 | 1216 / 544 / 546 / 546 | 41% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 12 | 43.2 / 42.9 / 42.8 / 42.8 | 0.41 / 0.42 / 0.42 / 0.42 | 1375 / 705 / 712 / 712 | 40% / 0% / 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 24 | 49.4 / 48.0 / 47.3 / 47.3 | 0.58 / 0.59 / 0.60 / 0.60 | 1640 / 1183 / 1214 / 1214 | 41% / 0% / 17% / 17% | +0.0% ± 0.0% | no difference |
| no | 4 | 1.47 | 8 | 10.7 / 8.9 / 8.9 / 8.9 | 2.64 / 3.14 / 3.14 / 3.14 | 1660 / 522 / 521 / 521 | 60% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 4 | 1.47 | 12 | 12.9 / 10.0 / 10.0 / 10.0 | 3.17 / 3.98 / 3.97 / 3.97 | 1732 / 713 / 760 / 768 | 60% / 0% / 7% / 7% | -0.3% ± 0.3% | better, under 2% |
| no | 4 | 1.47 | 24 | 22.4 / 17.5 / 17.5 / 17.5 | 3.14 / 3.98 / 4.03 / 4.00 | 1764 / 905 / 923 / 923 | 60% / 0% / 15% / 15% | -0.3% ± 0.5% | no difference |
| no | 4 | 5 | 8 | 23.0 / 22.4 / 22.4 / 22.4 | 1.18 / 1.21 / 1.21 / 1.21 | 1614 / 540 / 537 / 537 | 59% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 4 | 5 | 12 | 23.9 / 22.8 / 22.8 / 22.8 | 1.58 / 1.63 / 1.63 / 1.63 | 1723 / 698 / 716 / 716 | 60% / 0% / 2% / 2% | +0.0% ± 0.1% | no difference |
| no | 4 | 5 | 24 | 35.5 / 31.8 / 31.8 / 31.7 | 1.78 / 1.96 / 1.98 / 1.98 | 1795 / 991 / 1026 / 1021 | 60% / 0% / 19% / 19% | +0.2% ± 0.3% | no difference |
| no | 4 | 10 | 8 | 42.2 / 41.7 / 41.7 / 41.7 | 0.64 / 0.64 / 0.64 / 0.64 | 1629 / 542 / 542 / 542 | 60% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 42.6 / 42.1 / 42.1 / 42.1 | 0.86 / 0.87 / 0.87 / 0.87 | 1717 / 692 / 709 / 710 | 60% / 0% / 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 24 | 49.3 / 47.0 / 46.1 / 46.1 | 1.18 / 1.23 / 1.25 / 1.25 | 1822 / 1180 / 1229 / 1229 | 59% / 0% / 26% / 26% | +0.0% ± 0.0% | no difference |
| no | 8 | 1.47 | 8 | 11.2 / 9.0 / 9.0 / 9.0 | 4.95 / 5.99 / 5.99 / 5.99 | 1863 / 523 / 524 / 524 | 69% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 8 | 1.47 | 12 | 13.7 / 10.1 / 10.1 / 10.2 | 5.84 / 7.48 / 7.45 / 7.42 | 1924 / 726 / 787 / 791 | 70% / 0% / 9% / 9% | -0.1% ± 0.4% | no difference |
| no | 8 | 1.47 | 24 | 23.6 / 17.6 / 17.8 / 17.8 | 5.86 / 7.50 / 7.51 / 7.43 | 1935 / 899 / 945 / 946 | 70% / 0% / 18% / 19% | -0.0% ± 0.2% | no difference |
| no | 8 | 5 | 8 | 23.5 / 22.7 / 22.7 / 22.7 | 2.23 / 2.30 / 2.30 / 2.30 | 1861 / 544 / 541 / 541 | 70% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 8 | 5 | 12 | 24.5 / 23.2 / 23.2 / 23.2 | 2.91 / 3.03 / 3.03 / 3.03 | 1903 / 705 / 727 / 723 | 69% / 0% / 3% / 3% | +0.0% ± 0.1% | no difference |
| no | 8 | 5 | 24 | 36.7 / 32.4 / 32.3 / 32.3 | 3.25 / 3.57 / 3.58 / 3.65 | 1937 / 1001 / 1041 / 1046 | 70% / 0% / 23% / 23% | -0.1% ± 0.4% | no difference |
| no | 8 | 10 | 8 | 42.9 / 42.4 / 42.4 / 42.4 | 1.21 / 1.22 / 1.22 / 1.22 | 1854 / 547 / 543 / 543 | 70% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 43.3 / 42.8 / 42.8 / 42.8 | 1.60 / 1.62 / 1.62 / 1.62 | 1907 / 704 / 716 / 714 | 70% / 0% / 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 24 | 50.7 / 48.0 / 46.6 / 46.6 | 2.11 / 2.24 / 2.30 / 2.30 | 1968 / 1184 / 1267 / 1267 | 70% / 0% / 31% / 31% | +0.0% ± 0.0% | no difference |
| yes | 2 | 1.47 | 8 | 9.6 / 9.0 / 9.0 / 9.0 | 1.44 / 1.52 / 1.52 / 1.52 | 901 / 490 / 490 / 490 | 39% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 1.47 | 12 | 10.5 / 9.5 / 9.5 / 9.6 | 1.84 / 2.01 / 2.01 / 2.00 | 908 / 490 / 529 / 551 | 39% / 0% / 2% / 3% | -0.7% ± 0.4% | better, under 2% |
| yes | 2 | 1.47 | 24 | 17.7 / 15.4 / 15.8 / 15.8 | 1.93 / 2.20 / 2.12 / 2.15 | 941 / 490 / 591 / 588 | 40% / 0% / 6% / 6% | -0.2% ± 0.5% | no difference |
| yes | 2 | 5 | 8 | 23.0 / 22.7 / 22.7 / 22.7 | 0.58 / 0.58 / 0.58 / 0.58 | 909 / 490 / 490 / 490 | 41% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 5 | 12 | 23.5 / 23.0 / 23.0 / 23.0 | 0.77 / 0.78 / 0.78 / 0.78 | 921 / 490 / 516 / 516 | 40% / 0% / 1% / 1% | -0.0% ± 0.0% | no difference |
| yes | 2 | 5 | 24 | 32.8 / 30.5 / 31.0 / 30.9 | 0.93 / 0.98 / 0.97 / 0.97 | 998 / 496 / 629 / 630 | 40% / 0% / 8% / 9% | +0.1% ± 0.3% | no difference |
| yes | 2 | 10 | 8 | 42.6 / 42.5 / 42.5 / 42.5 | 0.31 / 0.31 / 0.31 / 0.31 | 908 / 490 / 490 / 490 | 41% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 12 | 43.0 / 42.7 / 42.7 / 42.7 | 0.41 / 0.42 / 0.42 / 0.42 | 927 / 490 / 506 / 507 | 40% / 0% / 1% / 1% | -0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 24 | 47.4 / 46.3 / 46.2 / 46.2 | 0.59 / 0.61 / 0.61 / 0.61 | 1086 / 510 / 714 / 714 | 39% / 0% / 12% / 12% | +0.0% ± 0.0% | no difference |
| yes | 4 | 1.47 | 8 | 10.1 / 8.9 / 8.9 / 8.9 | 2.79 / 3.15 / 3.16 / 3.16 | 1333 / 489 / 489 / 489 | 59% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 4 | 1.47 | 12 | 11.7 / 9.4 / 9.5 / 9.6 | 3.42 / 4.17 / 4.14 / 4.11 | 1350 / 489 / 573 / 591 | 59% / 0% / 5% / 5% | -0.5% ± 0.3% | better, under 2% |
| yes | 4 | 1.47 | 24 | 20.5 / 15.3 / 16.0 / 16.1 | 3.46 / 4.47 / 4.28 / 4.28 | 1433 / 489 / 666 / 680 | 60% / 0% / 11% / 11% | -0.6% ± 0.4% | better, under 2% |
| yes | 4 | 5 | 8 | 22.8 / 22.3 / 22.3 / 22.3 | 1.19 / 1.21 / 1.21 / 1.21 | 1348 / 489 / 489 / 489 | 60% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 12 | 23.5 / 22.6 / 22.6 / 22.6 | 1.59 / 1.64 / 1.64 / 1.64 | 1394 / 489 / 519 / 523 | 60% / 0% / 2% / 2% | -0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 24 | 34.5 / 30.2 / 30.9 / 30.9 | 1.81 / 2.07 / 2.01 / 2.04 | 1486 / 493 / 737 / 737 | 60% / 0% / 15% / 15% | +0.2% ± 0.4% | no difference |
| yes | 4 | 10 | 8 | 42.0 / 41.7 / 41.7 / 41.7 | 0.64 / 0.64 / 0.64 / 0.64 | 1349 / 489 / 489 / 489 | 60% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 42.4 / 41.9 / 41.9 / 41.9 | 0.87 / 0.88 / 0.87 / 0.87 | 1406 / 489 / 510 / 510 | 61% / 0% / 1% / 1% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 24 | 48.4 / 45.3 / 45.2 / 45.2 | 1.20 / 1.26 / 1.25 / 1.25 | 1555 / 511 / 875 / 875 | 60% / 0% / 21% / 21% | +0.0% ± 0.0% | no difference |
| yes | 8 | 1.47 | 8 | 10.8 / 9.0 / 9.0 / 9.0 | 5.11 / 6.02 / 6.01 / 6.01 | 1661 / 490 / 490 / 490 | 70% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 8 | 1.47 | 12 | 12.9 / 9.5 / 9.7 / 9.7 | 6.12 / 7.81 / 7.74 / 7.70 | 1697 / 490 / 595 / 609 | 70% / 0% / 6% / 7% | -0.4% ± 0.2% | better, under 2% |
| yes | 8 | 1.47 | 24 | 22.5 / 15.5 / 16.6 / 16.6 | 6.16 / 8.48 / 7.84 / 7.83 | 1744 / 490 / 729 / 730 | 70% / 0% / 14% / 14% | -0.3% ± 0.5% | no difference |
| yes | 8 | 5 | 8 | 23.4 / 22.7 / 22.7 / 22.7 | 2.24 / 2.30 / 2.30 / 2.30 | 1683 / 490 / 490 / 490 | 70% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 12 | 24.2 / 23.0 / 23.0 / 23.0 | 2.92 / 3.05 / 3.05 / 3.05 | 1722 / 490 / 532 / 534 | 70% / 0% / 2% / 2% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 24 | 36.1 / 30.6 / 31.7 / 31.7 | 3.29 / 3.76 / 3.67 / 3.63 | 1783 / 492 / 815 / 815 | 70% / 0% / 18% / 19% | +0.1% ± 0.5% | no difference |
| yes | 8 | 10 | 8 | 42.9 / 42.4 / 42.4 / 42.4 | 1.21 / 1.22 / 1.22 / 1.22 | 1700 / 490 / 490 / 490 | 70% / 0% / 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 43.2 / 42.6 / 42.6 / 42.6 | 1.60 / 1.62 / 1.62 / 1.62 | 1732 / 490 / 511 / 513 | 70% / 0% / 1% / 1% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 24 | 50.1 / 46.2 / 45.8 / 45.8 | 2.20 / 2.30 / 2.32 / 2.32 | 1812 / 509 / 951 / 951 | 70% / 0% / 25% / 25% | +0.0% ± 0.0% | no difference |

### T = 2 s

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 9.5 / 9.5 | 1.45 / 1.45 | 755 / 742 | 5% / 5% | +0.2% ± 0.4% | no difference |
| no | 2 | 1.47 | 12 | 12.8 / 12.8 | 1.56 / 1.55 | 965 / 973 | 12% / 12% | -0.2% ± 0.9% | no difference |
| no | 2 | 1.47 | 24 | 22.3 / 22.3 | 1.55 / 1.53 | 971 / 962 | 12% / 11% | +0.1% ± 0.6% | no difference |
| no | 2 | 5 | 8 | 23.0 / 23.0 | 0.58 / 0.58 | 876 / 876 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 2 | 5 | 12 | 23.8 / 23.8 | 0.76 / 0.76 | 1231 / 1230 | 8% / 8% | +0.1% ± 0.2% | no difference |
| no | 2 | 5 | 24 | 32.6 / 32.7 | 0.95 / 0.94 | 1509 / 1512 | 25% / 23% | -0.2% ± 0.5% | no difference |
| no | 2 | 10 | 8 | 42.7 / 42.7 | 0.31 / 0.31 | 912 / 912 | 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 12 | 43.2 / 43.2 | 0.41 / 0.41 | 1236 / 1237 | 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 24 | 45.8 / 45.7 | 0.62 / 0.61 | 1614 / 1619 | 16% / 16% | +0.0% ± 0.2% | no difference |
| no | 4 | 1.47 | 8 | 9.3 / 9.4 | 3.01 / 2.99 | 778 / 790 | 8% / 8% | -0.2% ± 0.2% | no difference |
| no | 4 | 1.47 | 12 | 12.7 / 12.7 | 3.18 / 3.18 | 995 / 992 | 19% / 19% | -0.1% ± 0.5% | no difference |
| no | 4 | 1.47 | 24 | 22.3 / 22.3 | 3.16 / 3.19 | 996 / 999 | 18% / 18% | +0.0% ± 0.5% | no difference |
| no | 4 | 5 | 8 | 22.6 / 22.6 | 1.20 / 1.20 | 875 / 874 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 4 | 5 | 12 | 23.4 / 23.4 | 1.60 / 1.60 | 1226 / 1227 | 8% / 9% | -0.0% ± 0.1% | no difference |
| no | 4 | 5 | 24 | 32.2 / 32.3 | 1.94 / 1.92 | 1505 / 1510 | 34% / 35% | -0.3% ± 0.3% | no difference |
| no | 4 | 10 | 8 | 42.0 / 42.0 | 0.64 / 0.64 | 923 / 923 | 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 42.5 / 42.5 | 0.87 / 0.87 | 1231 / 1231 | 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 24 | 44.7 / 44.7 | 1.28 / 1.28 | 1617 / 1606 | 22% / 23% | +0.0% ± 0.1% | no difference |
| no | 8 | 1.47 | 8 | 9.5 / 9.5 | 5.73 / 5.73 | 810 / 808 | 10% / 10% | +0.0% ± 0.3% | no difference |
| no | 8 | 1.47 | 12 | 12.9 / 13.0 | 6.03 / 6.03 | 1032 / 1036 | 23% / 23% | -0.2% ± 0.4% | no difference |
| no | 8 | 1.47 | 24 | 22.6 / 22.6 | 6.00 / 6.02 | 1003 / 1004 | 21% / 21% | -0.0% ± 0.3% | no difference |
| no | 8 | 5 | 8 | 23.0 / 23.0 | 2.27 / 2.28 | 878 / 879 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 8 | 5 | 12 | 23.8 / 23.8 | 2.98 / 2.97 | 1236 / 1237 | 9% / 10% | -0.0% ± 0.1% | no difference |
| no | 8 | 5 | 24 | 32.8 / 32.9 | 3.58 / 3.59 | 1523 / 1527 | 41% / 41% | -0.2% ± 0.2% | no difference |
| no | 8 | 10 | 8 | 42.7 / 42.7 | 1.21 / 1.21 | 924 / 924 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 43.2 / 43.2 | 1.61 / 1.61 | 1241 / 1238 | 2% / 3% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 24 | 45.3 / 45.3 | 2.33 / 2.33 | 1624 / 1632 | 24% / 25% | -0.0% ± 0.1% | no difference |
| yes | 2 | 1.47 | 8 | 9.1 / 9.2 | 1.50 / 1.49 | 557 / 567 | 4% / 4% | -0.3% ± 0.5% | no difference |
| yes | 2 | 1.47 | 12 | 11.9 / 11.9 | 1.67 / 1.65 | 636 / 628 | 10% / 9% | -0.2% ± 1.3% | no difference |
| yes | 2 | 1.47 | 24 | 20.6 / 20.7 | 1.69 / 1.64 | 603 / 608 | 7% / 7% | -0.3% ± 0.4% | no difference |
| yes | 2 | 5 | 8 | 22.7 / 22.7 | 0.58 / 0.58 | 491 / 492 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 2 | 5 | 12 | 23.1 / 23.1 | 0.78 / 0.78 | 542 / 544 | 3% / 3% | -0.0% ± 0.1% | no difference |
| yes | 2 | 5 | 24 | 29.7 / 29.6 | 1.02 / 1.02 | 713 / 721 | 15% / 15% | +0.3% ± 0.5% | no difference |
| yes | 2 | 10 | 8 | 42.5 / 42.5 | 0.31 / 0.31 | 490 / 490 | 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 12 | 42.7 / 42.7 | 0.42 / 0.42 | 497 / 498 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 24 | 44.5 / 44.5 | 0.63 / 0.63 | 640 / 655 | 7% / 8% | -0.1% ± 0.1% | no difference |
| yes | 4 | 1.47 | 8 | 9.1 / 9.1 | 3.09 / 3.09 | 596 / 605 | 6% / 6% | -0.1% ± 0.3% | no difference |
| yes | 4 | 1.47 | 12 | 12.0 / 12.0 | 3.33 / 3.33 | 728 / 734 | 15% / 15% | -0.2% ± 0.5% | no difference |
| yes | 4 | 1.47 | 24 | 20.9 / 21.0 | 3.36 / 3.32 | 710 / 718 | 13% / 14% | -0.5% ± 0.4% | better, under 2% |
| yes | 4 | 5 | 8 | 22.3 / 22.3 | 1.21 / 1.21 | 492 / 492 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 12 | 22.7 / 22.7 | 1.64 / 1.64 | 553 / 571 | 3% / 4% | -0.1% ± 0.1% | no difference |
| yes | 4 | 5 | 24 | 30.0 / 29.9 | 2.06 / 2.04 | 872 / 882 | 24% / 24% | +0.1% ± 0.4% | no difference |
| yes | 4 | 10 | 8 | 41.7 / 41.7 | 0.64 / 0.64 | 490 / 490 | 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 42.0 / 42.0 | 0.87 / 0.87 | 494 / 495 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 24 | 43.6 / 43.7 | 1.30 / 1.30 | 697 / 737 | 10% / 12% | -0.1% ± 0.1% | better, under 2% |
| yes | 8 | 1.47 | 8 | 9.2 / 9.2 | 5.87 / 5.87 | 619 / 632 | 7% / 8% | -0.1% ± 0.2% | no difference |
| yes | 8 | 1.47 | 12 | 12.4 / 12.4 | 6.17 / 6.26 | 816 / 825 | 19% / 20% | -0.1% ± 0.4% | no difference |
| yes | 8 | 1.47 | 24 | 21.5 / 21.5 | 6.21 / 6.26 | 782 / 788 | 17% / 17% | -0.2% ± 0.3% | no difference |
| yes | 8 | 5 | 8 | 22.7 / 22.7 | 2.30 / 2.30 | 492 / 493 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 12 | 23.1 / 23.1 | 3.04 / 3.04 | 560 / 579 | 4% / 5% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 24 | 30.8 / 30.9 | 3.78 / 3.74 | 991 / 998 | 29% / 30% | -0.1% ± 0.3% | no difference |
| yes | 8 | 10 | 8 | 42.4 / 42.4 | 1.22 / 1.22 | 490 / 490 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 42.7 / 42.7 | 1.62 / 1.62 | 496 / 497 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 24 | 44.4 / 44.4 | 2.36 / 2.37 | 725 / 776 | 11% / 14% | -0.1% ± 0.1% | better, under 2% |

### 8B speed

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 16.5 / 16.5 | 0.87 / 0.88 | 774 / 764 | 7% / 7% | +0.1% ± 1.0% | no difference |
| no | 2 | 1.47 | 12 | 24.7 / 24.8 | 0.85 / 0.84 | 941 / 941 | 11% / 10% | -0.4% ± 0.7% | no difference |
| no | 2 | 1.47 | 24 | 43.3 / 43.5 | 0.85 / 0.85 | 938 / 944 | 10% / 10% | -0.4% ± 0.8% | no difference |
| no | 2 | 5 | 8 | 28.4 / 28.4 | 0.48 / 0.48 | 734 / 741 | 4% / 4% | +0.0% ± 0.2% | no difference |
| no | 2 | 5 | 12 | 36.3 / 36.4 | 0.54 / 0.54 | 998 / 984 | 12% / 12% | -0.3% ± 0.5% | no difference |
| no | 2 | 5 | 24 | 63.7 / 63.6 | 0.53 / 0.54 | 1005 / 1002 | 12% / 12% | +0.1% ± 0.8% | no difference |
| no | 2 | 10 | 8 | 47.5 / 47.5 | 0.28 / 0.28 | 728 / 730 | 3% / 3% | -0.0% ± 0.1% | no difference |
| no | 2 | 10 | 12 | 52.5 / 52.6 | 0.35 / 0.35 | 1085 / 1089 | 15% / 15% | -0.2% ± 0.4% | no difference |
| no | 2 | 10 | 24 | 87.4 / 87.5 | 0.38 / 0.37 | 1135 / 1131 | 16% / 16% | -0.2% ± 0.3% | no difference |
| no | 4 | 1.47 | 8 | 16.6 / 16.7 | 1.74 / 1.75 | 822 / 829 | 12% / 12% | -0.4% ± 0.7% | no difference |
| no | 4 | 1.47 | 12 | 24.8 / 24.8 | 1.69 / 1.69 | 971 / 966 | 17% / 16% | +0.0% ± 0.5% | no difference |
| no | 4 | 1.47 | 24 | 43.5 / 43.6 | 1.69 / 1.67 | 961 / 958 | 16% / 16% | -0.2% ± 0.4% | no difference |
| no | 4 | 5 | 8 | 28.0 / 28.1 | 0.99 / 0.99 | 763 / 773 | 6% / 7% | -0.1% ± 0.2% | no difference |
| no | 4 | 5 | 12 | 36.0 / 36.1 | 1.10 / 1.10 | 1021 / 1031 | 20% / 20% | -0.3% ± 0.7% | no difference |
| no | 4 | 5 | 24 | 62.9 / 63.1 | 1.09 / 1.09 | 999 / 997 | 18% / 18% | -0.3% ± 0.4% | no difference |
| no | 4 | 10 | 8 | 46.7 / 46.7 | 0.58 / 0.58 | 735 / 734 | 4% / 4% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 51.2 / 51.2 | 0.75 / 0.74 | 1121 / 1128 | 23% / 24% | -0.1% ± 0.2% | no difference |
| no | 4 | 10 | 24 | 87.0 / 86.9 | 0.75 / 0.76 | 1147 / 1147 | 24% / 24% | +0.1% ± 0.4% | no difference |
| no | 8 | 1.47 | 8 | 17.0 / 17.2 | 3.35 / 3.32 | 878 / 895 | 15% / 16% | -0.7% ± 0.3% | better, under 2% |
| no | 8 | 1.47 | 12 | 25.3 / 25.3 | 3.28 / 3.29 | 998 / 991 | 21% / 20% | +0.1% ± 0.6% | no difference |
| no | 8 | 1.47 | 24 | 44.2 / 44.1 | 3.24 / 3.24 | 984 / 980 | 19% / 19% | +0.1% ± 0.3% | no difference |
| no | 8 | 5 | 8 | 28.4 / 28.4 | 1.89 / 1.89 | 778 / 786 | 7% / 8% | -0.1% ± 0.2% | no difference |
| no | 8 | 5 | 12 | 36.6 / 36.6 | 2.07 / 2.11 | 1053 / 1067 | 24% / 25% | +0.1% ± 0.5% | no difference |
| no | 8 | 5 | 24 | 63.9 / 64.0 | 2.06 / 2.07 | 1027 / 1028 | 22% / 22% | -0.1% ± 0.2% | no difference |
| no | 8 | 10 | 8 | 47.5 / 47.5 | 1.11 / 1.11 | 745 / 747 | 4% / 4% | -0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 51.6 / 51.5 | 1.40 / 1.40 | 1176 / 1180 | 29% / 29% | +0.1% ± 0.4% | no difference |
| no | 8 | 10 | 24 | 88.1 / 88.1 | 1.41 / 1.40 | 1163 / 1164 | 28% / 28% | +0.0% ± 0.3% | no difference |
| yes | 2 | 1.47 | 8 | 15.3 / 15.4 | 0.93 / 0.93 | 578 / 586 | 5% / 6% | -0.5% ± 0.6% | no difference |
| yes | 2 | 1.47 | 12 | 21.6 / 21.4 | 0.95 / 0.97 | 611 / 574 | 8% / 5% | +1.1% ± 1.1% | no difference |
| yes | 2 | 1.47 | 24 | 37.6 / 37.6 | 0.96 / 0.97 | 587 / 589 | 6% / 6% | +0.1% ± 0.5% | no difference |
| yes | 2 | 5 | 8 | 27.8 / 27.8 | 0.49 / 0.49 | 544 / 548 | 3% / 3% | +0.0% ± 0.2% | no difference |
| yes | 2 | 5 | 12 | 34.3 / 34.2 | 0.56 / 0.56 | 622 / 622 | 9% / 9% | +0.2% ± 0.6% | no difference |
| yes | 2 | 5 | 24 | 59.2 / 59.3 | 0.56 / 0.57 | 604 / 607 | 7% / 8% | -0.1% ± 0.4% | no difference |
| yes | 2 | 10 | 8 | 47.0 / 47.0 | 0.28 / 0.28 | 531 / 535 | 2% / 2% | -0.0% ± 0.1% | no difference |
| yes | 2 | 10 | 12 | 50.7 / 50.5 | 0.36 / 0.37 | 661 / 651 | 11% / 11% | +0.4% ± 0.4% | no difference |
| yes | 2 | 10 | 24 | 82.7 / 82.8 | 0.38 / 0.38 | 647 / 641 | 10% / 10% | -0.0% ± 0.1% | no difference |
| yes | 4 | 1.47 | 8 | 15.5 / 15.6 | 1.86 / 1.85 | 635 / 655 | 8% / 10% | -0.9% ± 0.8% | better, under 2% |
| yes | 4 | 1.47 | 12 | 22.2 / 22.2 | 1.88 / 1.88 | 698 / 695 | 13% / 13% | -0.2% ± 0.4% | no difference |
| yes | 4 | 1.47 | 24 | 38.5 / 38.6 | 1.88 / 1.86 | 666 / 669 | 11% / 11% | -0.2% ± 0.4% | no difference |
| yes | 4 | 5 | 8 | 27.4 / 27.5 | 1.01 / 1.01 | 578 / 579 | 5% / 5% | -0.1% ± 0.1% | no difference |
| yes | 4 | 5 | 12 | 34.2 / 34.4 | 1.15 / 1.14 | 728 / 740 | 15% / 16% | -0.5% ± 0.7% | no difference |
| yes | 4 | 5 | 24 | 60.1 / 59.9 | 1.15 / 1.14 | 731 / 713 | 15% / 14% | +0.2% ± 0.4% | no difference |
| yes | 4 | 10 | 8 | 46.3 / 46.3 | 0.59 / 0.59 | 545 / 549 | 3% / 3% | -0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 49.8 / 50.0 | 0.76 / 0.76 | 781 / 788 | 19% / 19% | -0.4% ± 0.6% | no difference |
| yes | 4 | 10 | 24 | 83.0 / 83.0 | 0.77 / 0.77 | 758 / 764 | 17% / 17% | -0.0% ± 0.5% | no difference |
| yes | 8 | 1.47 | 8 | 15.9 / 16.1 | 3.56 / 3.50 | 687 / 730 | 11% / 14% | -1.6% ± 0.3% | better, under 2% |
| yes | 8 | 1.47 | 12 | 23.1 / 23.1 | 3.52 / 3.55 | 763 / 767 | 16% / 16% | -0.1% ± 0.8% | no difference |
| yes | 8 | 1.47 | 24 | 39.9 / 40.0 | 3.54 / 3.54 | 731 / 738 | 14% / 14% | -0.3% ± 0.4% | no difference |
| yes | 8 | 5 | 8 | 27.8 / 27.8 | 1.92 / 1.92 | 589 / 599 | 5% / 6% | -0.0% ± 0.1% | no difference |
| yes | 8 | 5 | 12 | 35.3 / 35.3 | 2.14 / 2.14 | 822 / 826 | 20% / 20% | -0.1% ± 0.5% | no difference |
| yes | 8 | 5 | 24 | 61.3 / 61.3 | 2.12 / 2.16 | 782 / 787 | 17% / 18% | +0.1% ± 0.3% | no difference |
| yes | 8 | 10 | 8 | 47.0 / 47.0 | 1.12 / 1.12 | 544 / 551 | 3% / 3% | +0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 50.5 / 50.4 | 1.41 / 1.42 | 881 / 877 | 24% / 24% | +0.1% ± 0.3% | no difference |
| yes | 8 | 10 | 24 | 84.8 / 84.9 | 1.44 / 1.46 | 848 / 847 | 22% / 22% | -0.0% ± 0.2% | no difference |

### no wait cap

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 9.5 / 9.5 | 1.46 / 1.45 | 752 / 753 | 5% / 5% | -0.0% ± 0.3% | no difference |
| no | 2 | 1.47 | 12 | 12.8 / 12.8 | 1.56 / 1.57 | 987 / 977 | 13% / 12% | +0.2% ± 1.0% | no difference |
| no | 2 | 1.47 | 24 | 22.5 / 22.4 | 1.55 / 1.53 | 977 / 975 | 12% / 11% | +0.3% ± 0.5% | no difference |
| no | 2 | 5 | 8 | 22.9 / 22.9 | 0.58 / 0.58 | 725 / 720 | 3% / 3% | +0.1% ± 0.1% | no difference |
| no | 2 | 5 | 12 | 24.6 / 24.4 | 0.74 / 0.75 | 1108 / 1100 | 16% / 13% | +0.9% ± 0.4% | worse, under 2% |
| no | 2 | 5 | 24 | 39.1 / 38.8 | 0.81 / 0.82 | 1213 / 1216 | 18% / 16% | +0.6% ± 0.8% | no difference |
| no | 2 | 10 | 8 | 42.6 / 42.6 | 0.31 / 0.31 | 709 / 714 | 1% / 2% | -0.0% ± 0.0% | no difference |
| no | 2 | 10 | 12 | 43.3 / 43.2 | 0.41 / 0.41 | 1112 / 1105 | 13% / 10% | +0.1% ± 0.1% | no difference |
| no | 2 | 10 | 24 | 52.1 / 51.5 | 0.56 / 0.56 | 1444 / 1441 | 23% / 20% | +1.3% ± 0.9% | worse, under 2% |
| no | 4 | 1.47 | 8 | 9.4 / 9.4 | 2.99 / 3.00 | 792 / 793 | 9% / 8% | +0.1% ± 0.5% | no difference |
| no | 4 | 1.47 | 12 | 12.8 / 12.7 | 3.16 / 3.17 | 1021 / 1002 | 20% / 18% | +0.4% ± 0.3% | worse, under 2% |
| no | 4 | 1.47 | 24 | 22.3 / 22.4 | 3.15 / 3.17 | 996 / 994 | 18% / 18% | -0.2% ± 0.6% | no difference |
| no | 4 | 5 | 8 | 22.5 / 22.5 | 1.20 / 1.20 | 740 / 743 | 3% / 4% | -0.0% ± 0.0% | no difference |
| no | 4 | 5 | 12 | 24.0 / 23.9 | 1.57 / 1.58 | 1157 / 1135 | 25% / 21% | +0.3% ± 0.4% | no difference |
| no | 4 | 5 | 24 | 38.8 / 38.6 | 1.64 / 1.65 | 1211 / 1214 | 26% / 25% | +0.5% ± 0.9% | no difference |
| no | 4 | 10 | 8 | 41.8 / 41.8 | 0.64 / 0.64 | 723 / 723 | 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 42.3 / 42.3 | 0.87 / 0.87 | 1127 / 1124 | 16% / 16% | -0.0% ± 0.1% | no difference |
| no | 4 | 10 | 24 | 50.9 / 50.5 | 1.16 / 1.15 | 1453 / 1445 | 34% / 30% | +0.7% ± 0.8% | no difference |
| no | 8 | 1.47 | 8 | 9.5 / 9.5 | 5.74 / 5.71 | 803 / 814 | 9% / 10% | -0.3% ± 0.2% | better, under 2% |
| no | 8 | 1.47 | 12 | 13.0 / 13.0 | 5.97 / 5.92 | 1045 / 1055 | 24% / 24% | -0.4% ± 0.3% | better, under 2% |
| no | 8 | 1.47 | 24 | 22.7 / 22.7 | 5.92 / 5.92 | 1021 / 1018 | 22% / 22% | -0.3% ± 0.6% | no difference |
| no | 8 | 5 | 8 | 22.9 / 22.9 | 2.28 / 2.29 | 741 / 743 | 3% / 3% | +0.0% ± 0.0% | no difference |
| no | 8 | 5 | 12 | 24.1 / 24.0 | 2.95 / 2.95 | 1217 / 1205 | 30% / 28% | +0.4% ± 0.3% | worse, under 2% |
| no | 8 | 5 | 24 | 39.3 / 39.1 | 3.15 / 3.16 | 1240 / 1232 | 32% / 29% | +0.6% ± 0.7% | no difference |
| no | 8 | 10 | 8 | 42.5 / 42.5 | 1.22 / 1.22 | 732 / 731 | 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 43.0 / 43.0 | 1.61 / 1.61 | 1146 / 1152 | 18% / 18% | -0.0% ± 0.0% | no difference |
| no | 8 | 10 | 24 | 51.6 / 51.4 | 2.11 / 2.12 | 1474 / 1463 | 40% / 36% | +0.3% ± 0.5% | no difference |
| yes | 2 | 1.47 | 8 | 9.2 / 9.2 | 1.49 / 1.50 | 573 / 568 | 5% / 4% | +0.0% ± 0.4% | no difference |
| yes | 2 | 1.47 | 12 | 11.9 / 11.8 | 1.65 / 1.66 | 663 / 619 | 12% / 8% | +1.0% ± 0.6% | worse, under 2% |
| yes | 2 | 1.47 | 24 | 20.7 / 20.7 | 1.65 / 1.69 | 633 / 618 | 9% / 8% | +0.4% ± 0.6% | no difference |
| yes | 2 | 5 | 8 | 22.8 / 22.8 | 0.58 / 0.58 | 533 / 530 | 2% / 2% | -0.0% ± 0.1% | no difference |
| yes | 2 | 5 | 12 | 24.0 / 23.8 | 0.76 / 0.76 | 717 / 661 | 15% / 11% | +0.6% ± 0.4% | worse, under 2% |
| yes | 2 | 5 | 24 | 37.1 / 36.8 | 0.84 / 0.86 | 742 / 667 | 16% / 11% | +1.0% ± 1.8% | no difference |
| yes | 2 | 10 | 8 | 42.5 / 42.5 | 0.31 / 0.31 | 511 / 510 | 1% / 1% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 12 | 43.0 / 43.0 | 0.41 / 0.41 | 685 / 645 | 11% / 9% | +0.1% ± 0.1% | worse, under 2% |
| yes | 2 | 10 | 24 | 49.4 / 48.6 | 0.59 / 0.59 | 869 / 687 | 23% / 10% | +1.8% ± 1.0% | worse, under 2% |
| yes | 4 | 1.47 | 8 | 9.1 / 9.1 | 3.09 / 3.08 | 603 / 618 | 6% / 7% | -0.2% ± 0.3% | no difference |
| yes | 4 | 1.47 | 12 | 12.1 / 12.1 | 3.34 / 3.34 | 788 / 750 | 18% / 15% | +0.2% ± 0.6% | no difference |
| yes | 4 | 1.47 | 24 | 21.1 / 21.1 | 3.36 / 3.32 | 752 / 740 | 15% / 15% | +0.2% ± 0.7% | no difference |
| yes | 4 | 5 | 8 | 22.4 / 22.4 | 1.21 / 1.21 | 544 / 543 | 3% / 3% | +0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 12 | 23.7 / 23.5 | 1.59 / 1.60 | 892 / 823 | 24% / 20% | +0.8% ± 0.4% | worse, under 2% |
| yes | 4 | 5 | 24 | 37.3 / 36.8 | 1.74 / 1.76 | 900 / 824 | 24% / 20% | +1.5% ± 1.0% | worse, under 2% |
| yes | 4 | 10 | 8 | 41.7 / 41.7 | 0.64 / 0.64 | 523 / 524 | 2% / 2% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 42.1 / 42.1 | 0.87 / 0.87 | 753 / 742 | 15% / 15% | -0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 24 | 49.6 / 48.2 | 1.18 / 1.20 | 1075 / 887 | 32% / 22% | +2.8% ± 0.9% | WORSE |
| yes | 8 | 1.47 | 8 | 9.2 / 9.3 | 5.88 / 5.85 | 631 / 651 | 8% / 9% | -0.4% ± 0.2% | better, under 2% |
| yes | 8 | 1.47 | 12 | 12.5 / 12.5 | 6.21 / 6.23 | 868 / 860 | 22% / 21% | -0.0% ± 0.5% | no difference |
| yes | 8 | 1.47 | 24 | 21.7 / 21.8 | 6.17 / 6.10 | 818 / 827 | 19% / 19% | -0.5% ± 0.4% | better, under 2% |
| yes | 8 | 5 | 8 | 22.7 / 22.7 | 2.30 / 2.30 | 548 / 548 | 3% / 3% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 12 | 23.9 / 23.8 | 2.97 / 2.97 | 993 / 951 | 28% / 26% | +0.3% ± 0.4% | no difference |
| yes | 8 | 5 | 24 | 38.4 / 38.0 | 3.20 / 3.16 | 1031 / 952 | 30% / 26% | +1.3% ± 0.9% | worse, under 2% |
| yes | 8 | 10 | 8 | 42.4 / 42.4 | 1.22 / 1.22 | 523 / 522 | 2% / 2% | +0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 42.8 / 42.8 | 1.62 / 1.62 | 786 / 778 | 17% / 17% | +0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 24 | 50.8 / 49.5 | 2.14 / 2.19 | 1216 / 1021 | 39% / 29% | +2.6% ± 0.5% | WORSE |

### no wait cap, T = 2 s

| Offload | Instances | Pause (s) | Agents per instance | JCT (s) | Throughput (jobs/s) | Prefill per turn (tokens) | Moves (% of turns) | ours vs ours-no-ttl, JCT | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| no | 2 | 1.47 | 8 | 9.5 / 9.5 | 1.46 / 1.45 | 752 / 753 | 5% / 5% | -0.0% ± 0.3% | no difference |
| no | 2 | 1.47 | 12 | 12.8 / 12.8 | 1.56 / 1.57 | 987 / 977 | 13% / 12% | +0.2% ± 1.0% | no difference |
| no | 2 | 1.47 | 24 | 22.5 / 22.4 | 1.55 / 1.53 | 977 / 975 | 12% / 11% | +0.3% ± 0.5% | no difference |
| no | 2 | 5 | 8 | 23.0 / 23.0 | 0.58 / 0.58 | 876 / 876 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 2 | 5 | 12 | 23.8 / 23.8 | 0.76 / 0.76 | 1233 / 1236 | 7% / 7% | +0.0% ± 0.2% | no difference |
| no | 2 | 5 | 24 | 32.6 / 32.6 | 0.94 / 0.94 | 1507 / 1520 | 24% / 23% | -0.1% ± 0.8% | no difference |
| no | 2 | 10 | 8 | 42.7 / 42.7 | 0.31 / 0.31 | 912 / 912 | 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 12 | 43.2 / 43.2 | 0.41 / 0.41 | 1239 / 1238 | 2% / 2% | +0.0% ± 0.0% | no difference |
| no | 2 | 10 | 24 | 45.7 / 45.8 | 0.62 / 0.61 | 1613 / 1616 | 17% / 16% | -0.1% ± 0.2% | no difference |
| no | 4 | 1.47 | 8 | 9.4 / 9.4 | 2.99 / 3.00 | 792 / 793 | 9% / 8% | +0.1% ± 0.5% | no difference |
| no | 4 | 1.47 | 12 | 12.8 / 12.7 | 3.16 / 3.17 | 1021 / 1002 | 20% / 18% | +0.4% ± 0.3% | worse, under 2% |
| no | 4 | 1.47 | 24 | 22.3 / 22.4 | 3.15 / 3.17 | 996 / 994 | 18% / 18% | -0.2% ± 0.6% | no difference |
| no | 4 | 5 | 8 | 22.6 / 22.6 | 1.20 / 1.20 | 875 / 874 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 4 | 5 | 12 | 23.4 / 23.4 | 1.60 / 1.60 | 1219 / 1226 | 8% / 9% | -0.1% ± 0.1% | better, under 2% |
| no | 4 | 5 | 24 | 32.3 / 32.3 | 1.97 / 1.94 | 1503 / 1505 | 35% / 34% | -0.0% ± 0.4% | no difference |
| no | 4 | 10 | 8 | 42.0 / 42.0 | 0.64 / 0.64 | 923 / 923 | 0% / 0% | +0.0% ± 0.0% | no difference |
| no | 4 | 10 | 12 | 42.5 / 42.5 | 0.87 / 0.87 | 1230 / 1231 | 2% / 2% | -0.0% ± 0.0% | no difference |
| no | 4 | 10 | 24 | 44.7 / 44.7 | 1.28 / 1.28 | 1607 / 1616 | 22% / 22% | -0.1% ± 0.1% | no difference |
| no | 8 | 1.47 | 8 | 9.5 / 9.5 | 5.74 / 5.71 | 803 / 814 | 9% / 10% | -0.3% ± 0.2% | better, under 2% |
| no | 8 | 1.47 | 12 | 13.0 / 13.0 | 5.97 / 5.92 | 1045 / 1055 | 24% / 24% | -0.4% ± 0.3% | better, under 2% |
| no | 8 | 1.47 | 24 | 22.7 / 22.7 | 5.92 / 5.92 | 1021 / 1018 | 22% / 22% | -0.3% ± 0.6% | no difference |
| no | 8 | 5 | 8 | 23.0 / 23.0 | 2.27 / 2.27 | 877 / 877 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 8 | 5 | 12 | 23.7 / 23.8 | 2.98 / 2.98 | 1230 / 1240 | 9% / 10% | -0.0% ± 0.1% | no difference |
| no | 8 | 5 | 24 | 32.9 / 33.0 | 3.64 / 3.57 | 1526 / 1523 | 41% / 40% | -0.4% ± 0.3% | better, under 2% |
| no | 8 | 10 | 8 | 42.7 / 42.7 | 1.21 / 1.21 | 924 / 924 | 1% / 1% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 12 | 43.2 / 43.2 | 1.61 / 1.61 | 1241 / 1240 | 3% / 3% | +0.0% ± 0.0% | no difference |
| no | 8 | 10 | 24 | 45.4 / 45.4 | 2.33 / 2.33 | 1633 / 1636 | 25% / 25% | +0.0% ± 0.1% | no difference |
| yes | 2 | 1.47 | 8 | 9.2 / 9.2 | 1.49 / 1.50 | 573 / 568 | 5% / 4% | +0.0% ± 0.4% | no difference |
| yes | 2 | 1.47 | 12 | 11.9 / 11.8 | 1.65 / 1.66 | 663 / 619 | 12% / 8% | +1.0% ± 0.6% | worse, under 2% |
| yes | 2 | 1.47 | 24 | 20.7 / 20.7 | 1.65 / 1.69 | 633 / 618 | 9% / 8% | +0.4% ± 0.6% | no difference |
| yes | 2 | 5 | 8 | 22.7 / 22.7 | 0.58 / 0.58 | 491 / 492 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 2 | 5 | 12 | 23.1 / 23.1 | 0.78 / 0.78 | 557 / 555 | 4% / 4% | +0.0% ± 0.1% | no difference |
| yes | 2 | 5 | 24 | 29.9 / 29.7 | 1.00 / 1.01 | 785 / 709 | 19% / 14% | +0.6% ± 0.3% | worse, under 2% |
| yes | 2 | 10 | 8 | 42.5 / 42.5 | 0.31 / 0.31 | 490 / 490 | 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 12 | 42.7 / 42.7 | 0.42 / 0.42 | 496 / 497 | 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 2 | 10 | 24 | 44.5 / 44.5 | 0.63 / 0.63 | 673 / 673 | 8% / 8% | +0.1% ± 0.1% | no difference |
| yes | 4 | 1.47 | 8 | 9.1 / 9.1 | 3.09 / 3.08 | 603 / 618 | 6% / 7% | -0.2% ± 0.3% | no difference |
| yes | 4 | 1.47 | 12 | 12.1 / 12.1 | 3.34 / 3.34 | 788 / 750 | 18% / 15% | +0.2% ± 0.6% | no difference |
| yes | 4 | 1.47 | 24 | 21.1 / 21.1 | 3.36 / 3.32 | 752 / 740 | 15% / 15% | +0.2% ± 0.7% | no difference |
| yes | 4 | 5 | 8 | 22.3 / 22.3 | 1.21 / 1.21 | 492 / 492 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 4 | 5 | 12 | 22.7 / 22.7 | 1.64 / 1.64 | 565 / 573 | 4% / 4% | -0.1% ± 0.1% | no difference |
| yes | 4 | 5 | 24 | 30.2 / 30.0 | 2.03 / 2.05 | 971 / 904 | 29% / 25% | +0.6% ± 0.6% | no difference |
| yes | 4 | 10 | 8 | 41.7 / 41.7 | 0.64 / 0.64 | 490 / 490 | 0% / 0% | +0.0% ± 0.0% | no difference |
| yes | 4 | 10 | 12 | 42.0 / 42.0 | 0.87 / 0.87 | 495 / 497 | 0% / 0% | -0.0% ± 0.0% | better, under 2% |
| yes | 4 | 10 | 24 | 43.7 / 43.7 | 1.30 / 1.30 | 723 / 752 | 11% / 12% | -0.1% ± 0.1% | better, under 2% |
| yes | 8 | 1.47 | 8 | 9.2 / 9.3 | 5.88 / 5.85 | 631 / 651 | 8% / 9% | -0.4% ± 0.2% | better, under 2% |
| yes | 8 | 1.47 | 12 | 12.5 / 12.5 | 6.21 / 6.23 | 868 / 860 | 22% / 21% | -0.0% ± 0.5% | no difference |
| yes | 8 | 1.47 | 24 | 21.7 / 21.8 | 6.17 / 6.10 | 818 / 827 | 19% / 19% | -0.5% ± 0.4% | better, under 2% |
| yes | 8 | 5 | 8 | 22.7 / 22.7 | 2.30 / 2.30 | 492 / 493 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 5 | 12 | 23.1 / 23.1 | 3.05 / 3.04 | 560 / 576 | 4% / 5% | -0.0% ± 0.0% | better, under 2% |
| yes | 8 | 5 | 24 | 31.3 / 31.3 | 3.76 / 3.74 | 1088 / 1074 | 34% / 33% | -0.2% ± 0.5% | no difference |
| yes | 8 | 10 | 8 | 42.4 / 42.4 | 1.22 / 1.22 | 490 / 490 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 12 | 42.7 / 42.7 | 1.62 / 1.62 | 495 / 496 | 0% / 0% | -0.0% ± 0.0% | no difference |
| yes | 8 | 10 | 24 | 44.4 / 44.4 | 2.36 / 2.36 | 742 / 792 | 12% / 14% | -0.1% ± 0.1% | better, under 2% |
