# Queue term for adaptive TTL: plan and prediction

Written 2026-12-22, before any run.

## The change

Fork branch `ttl-queue-term` (from `ttl-offload-aware`), flag `--kv-pin-queue-term`, off by default,
so every earlier run reproduces. Adaptive still picks the T that maximizes gain × F(T) − cost × H(T).
The cost side is unchanged. The gain gets one more term:

    before:  gain = c·L                (with offload: reload time for blocks in the CPU, c for the rest)
    after:   gain = c·L + η·Q          (same reload pricing for the c·L part)

- **Q**: the mean queue wait of the last 50 returning turns whose job held no pin when they arrived.
  The wait runs from arrival to first admission. Pinned turns are left out, or pins would lower their
  own gain. Q is 0 until 10 such turns have been seen.
- **η = −Corr(k, N − k)** over finished jobs, with one pair per pin decision: k turns done, N − k
  still to come. If jobs further along have fewer turns left, a turn that skips the queue shortens
  mean job time. η measures how true that is. It is 0 until 5 jobs have finished. On our workload
  (5 to 15 turns per job, uniform), η ≈ 0.84.
- **How the server knows a job is done**: the client sends `is_last_step` on the job's last turn
  (`vllm_xargs`). When that turn completes, N is the job's count of finished turns. An aborted job is
  dropped, not counted.
- **`--kv-pin-queue-cap S`** bounds Q (0 = no cap). See the feedback loop below.
- Each pin decision is logged: `KV pin decision: job J, Q … s, eta …, T … s`.

## Feedback loop

With `--kv-reorder`, a pinned turn goes ahead of unpinned ones. The wait doesn't go away: it moves to
the unpinned turns. Their waits are exactly what Q measures, so Q rises, more turns are pinned, and
the remaining unpinned turns wait even longer. In the simulator at A = 12:

| | Unpinned turn wait (s) | Pins per run | Q (s), mean / max |
|---|---|---|---|
| Adaptive, no queue term | 0.51 | 56 | – |
| Queue term, no cap | 2.45 | 182 | 1.77 / 2.58 |
| Queue term, cap 1.0 s | 1.26 | 145 | 1.00 / 1.00 |
| Queue term, cap 0.5 s | 0.80 | 102 | 0.50 / 0.50 |

The loop stops only when the cost side wins, which at A = 12 is near "pin everything". A cap bounds
Q, so it bounds the loop. It doesn't remove it: Q still settles at the cap, above the 0.5 s wait seen
without pins. The fork test `test_pins_feed_q_without_a_cap_and_the_cap_holds_it` reproduces the loop
in a toy queue: Q climbs every round without a cap, and stays at the cap with one.

## Configs

At 20 GiB offload, A = 12 and A = 16, pause seeds 1–3, workload seed 1, exponential pauses: 24
measured runs. Every config is paired with stock + offload on the same pause seed.

| Config | Run config (`configs/runs/`) |
|---|---|
| Stock + offload | `llama8b-awq-1024-offload20.json` |
| Adaptive + reorder + offload (auto), no queue term | `llama8b-awq-1024-adaptive-reorder-mw5-offload20.json` |
| Adaptive + queue term, no cap | `llama8b-awq-1024-adaptive-q-reorder-mw5-offload20.json` |
| Adaptive + queue term, cap 0.5 s | `llama8b-awq-1024-adaptive-q0.5-reorder-mw5-offload20.json` |

Order:
- **Fork checkout:** `~/vllm-kvlease` detached at fork branch `ttl-queue-term`, restored afterwards.
  The lab's checkout has no access to the fork, so push the branch to it over ssh, as in
  `offload-aware-1.md`.
- **Stock + offload:** one server start, an A = 8 warm-up on pause seed 4, then A 12/16 × P 1–3.
- **Each adaptive config, each A and P:** a fresh server, a warm-up at the same A on pause seed 4,
  then the measured run. This is the run-order rule in `decisions.md`.

Checks:
- In every adaptive run, created + skipped = 192.
- With the queue term, each fresh server's log has 384 `KV pin decision` lines (warm-up plus measured
  run), and η is between 0.8 and 0.9 by the measured run.
- No server log contains the "using recompute" warning.

## Prediction

From the router simulator with the fork's rule and the reload speed measured in `offload-aware-1.md`
(4.91e-6 s/token). Mean job time in seconds, mean over pause seeds 1–3 (min to max), and the change vs
stock + offload:

| Config | A = 12 | vs stock + offload | A = 16 | vs stock + offload |
|---|---|---|---|---|
| Stock + offload | 17.18 (16.89 to 17.76) | – | 21.38 (21.07 to 21.87) | – |
| Adaptive, no queue term | 17.77 (17.20 to 18.37) | +3.4% | 21.38 (21.09 to 21.90) | 0.0% |
| Queue term, no cap | 22.05 (21.71 to 22.38) | +28.3% | 23.18 (22.58 to 23.80) | +8.4% |
| Queue term, cap 0.5 s | 18.98 (18.60 to 19.66) | +10.5% | 21.93 (21.56 to 22.43) | +2.6% |

Pins per run at A = 12: 56 / 182 / 102 (no term / no cap / cap 0.5). At A = 16: 24 / 80 / 41.

What I expect:
1. **The queue term makes adaptive slower, not faster, at both A.** With no cap at A = 12, it is
   close to fixed T = 2 (+16.9% measured, +24.7% simulated). The simulator overstated T = 2 at A = 12
   by about 8 points, so I expect +15% to +30%. At A = 16, +4% to +12%.
2. **The cap at 0.5 s sits between**: +5% to +12% at A = 12 and 0% to +5% at A = 16.
3. **Pins follow Q.** No cap at A = 12 pins 150 or more of 192 turns. Logged Q climbs during the run,
   from about 0.5 s toward 2 s.
4. **Why it doesn't help:** reorder already serves older jobs first, so the turns that skip the queue
   through a pin gain little. The wait just moves to other jobs, and the pins hold memory that other
   turns need.

**The prediction is wrong if** the uncapped queue term is within 3% of adaptive with no queue term,
or faster, at A = 12, or if it pins fewer than 120 turns per run there.

**Absolute times:** on measured configs the simulator ran 5–9% low, so I'm predicting the gaps, not
the times.

## No-offload grid

Written 2026-12-22, before any run. The offload prediction above is unchanged; this grid is run
first, and the offload grid is not run yet.

A = 12 and A = 16, pause seeds 1–3, workload seed 1, exponential pauses, no offload: 24 measured runs,
each paired with stock on the same pause seed. All three reorder configs use overnight-1's settings,
`--kv-reorder --kv-reorder-max-wait 0.0`. Fork `~/vllm-kvlease` detached at `ttl-queue-term` for
every fork config.

| Config | Run config (`configs/runs/`) |
|---|---|
| Stock | `llama8b-awq-1024.json` |
| Fixed T = 2 s + reorder | `llama8b-awq-1024-ttl2-reorder.json` |
| Adaptive + reorder, queue term off | `llama8b-awq-1024-adaptive-qoff-reorder.json` |
| Adaptive + reorder, queue term on, no cap | `llama8b-awq-1024-adaptive-q-reorder.json` |

Order, as in overnight-1: stock and T = 2 s each get one server start and one A = 8 warm-up, then
A 12/16 × P 1–3. Each adaptive run gets a fresh server and an A = 8 warm-up on pause seed 4.

The term helps if it beats term off on mean job time in every pause seed at both A. Reported
separately: whether it comes within 3% of fixed T = 2 s + reorder.

Prediction: with the term on, adaptive pins more turns than the 73 of 192 at A = 12 and 30 of 192 at
A = 16 seen in overnight-1. Its mean job time lands between term off and T = 2 s + reorder at both
loads.
