# Routing check on the lab: round-robin vs sticky

Status: not run. The harness was tested against fake servers only, on the Mac.

12 runs: A = 16 and 24 agents in total (8 and 12 per server on average), pause seeds 1 to 3, both
policies. Stock vLLM, no pins, no offload. 96 jobs per run, so 48 per server, as in the simulation.

## Memory

| Per server | MiB |
|---|---|
| Weights (`casperhansen/llama-3.2-3b-instruct-awq`) | 2,148 |
| Runtime overhead (estimated from the 8B server) | ~1,200 |
| KV cache, 1,024 blocks of 1.75 MiB | 1,792 |
| **Expected** | **~5,140** |
| Allowed by `--gpu-memory-utilization 0.45` | 5,527 of 12,282 |

Two servers should use about 10,300 MiB. vLLM refuses to start unless its full 5,527 MiB is free, so
the second starts after the first is healthy, when about 7,100 MiB should be left.

## What the simulator predicts

Same 96 jobs and pause seeds as the lab runs, no pins or reorder, written down before any lab run.
It gives each server its own GPU. Sharing one card slows both, so the second set of columns runs
everything at half speed, as if both servers were always busy. The truth should lie between.

| A | Policy | Hit rate | JCT (s) | Jobs/s | Hit rate, half speed | JCT (s), half speed | Jobs/s, half speed |
|---|---|---|---|---|---|---|---|
| 16 | round-robin | 25.1% | 10.91 | 1.32 | 23.6% | 18.76 | 0.79 |
| 16 | sticky | 51.9% | 9.94 | 1.44 | 48.7% | 15.79 | 0.94 |
| 24 | round-robin | 12.7% | 14.05 | 1.49 | 13.9% | 27.44 | 0.79 |
| 24 | sticky | 23.4% | 13.38 | 1.56 | 11.7% | 26.78 | 0.82 |

- **A = 16:** round-robin JCT 9% to 22% higher, in every pause seed.
- **A = 24:** only 1% to 7% higher, and hit rates may come out about equal. The cache is so short of
  space that stock vLLM evicts most jobs under either policy.

The check supports the simulator if sticky has lower JCT and computes less prefill in all three
A = 16 pairs. A = 24 is too close to call in advance.

This compares policies on one shared GPU. It does not show a multi-GPU speedup.

## Prompt for Session 1

```text
[LAB] Routing check: round-robin vs sticky over 2 vLLM servers on one GPU. 12 measured runs.
Start only when your current GPU work is finished. Follow docs/router-check-plan.md on branch router.
Don't change code or settings; if something fails, stop and report.

Setup
1. On the lab, make a separate checkout so ~/kv-lease stays as it is:
     cd ~/kv-lease && git fetch origin && git worktree add --detach ~/kv-lease-router origin/router
     cd ~/kv-lease-router && source ~/kvlease-env/bin/activate
2. Download the model first, so startup does not time out (about 2.2 GB):
     python -c "from huggingface_hub import snapshot_download as d; d('casperhansen/llama-3.2-3b-instruct-awq')"
3. Run nvidia-smi. Stop your own server if it is still up, from the checkout that started it with
   serve.py --stop. Never stop another user's process. If another user is on the GPU, stop and tell me.
4. Start both servers. It starts 8001, then 8002, and refuses if another user holds more than 1 GB:
     python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json
   Check that both report 1,024 KV blocks. Record nvidia-smi memory. If the second one does not fit,
   report the vLLM error and stop.

Runs (warm-up first, not measured; the order of the two policies alternates)
     set -e
     S=http://localhost:8001,http://localhost:8002
     run() { python -m kvlease.bench.run configs/runs/llama3b-awq-1024-x2.json --servers $S --route $1 \
       --agents $2 --total-jobs 96 --pause-seed $3 --out results/route-$1-a$2-p$3.jsonl; }
     run sticky 16 4
     for a in 16 24; do
       run round-robin $a 1; run sticky $a 1
       run sticky $a 2;      run round-robin $a 2
       run round-robin $a 3; run sticky $a 3
     done
   Put this in a script and run it detached with a log. The simulator puts a run at 1 to 2 minutes, so
   expect about 15 to 25 minutes in all. Before each run, check no other process has joined the GPU.

Check every run
- 96 of 96 jobs, 480 turns, 0 errors, first-turn hit rate under 5%.
- round-robin: 240 turns per server. sticky: 0 turns moved in on both servers.
- The two policies of a pair have the same jobs in their .workload.json files.
- The totals equal the sum of the two servers' counters.

Afterwards
- Stop both: python -m kvlease.bench.serve_pair configs/runs/llama3b-awq-1024-x2.json --stop
- Write docs/runs/router-check-1.md. One table per A with, for each policy, mean (min to max) over pause
  seeds of: JCT mean and p95, TTFT mean, jobs/s, prefill computed, total hit rate, preemptions, waiting
  mean. Add the paired difference (round-robin minus sticky) per pause seed, and per server: turn share,
  jobs started, hit rate, waiting mean.
- Put the predictions from docs/router-check-plan.md beside the results and say plainly where they
  disagree. Don't change the predictions.
- Commit the doc on router with a short human message, no Claude lines, push, show me the tables and stop.
```
