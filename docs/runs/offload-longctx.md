# Offload with longer conversations: stopped at the stock check

Date: 2026-12-21, 14:09 to 14:27

Goal: check whether longer histories make pins help on top of offload. The job was stopped
because the one stock check run took more than 15 minutes, before any measured run.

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
(`llama8b-awq-1024-ml16k.json`, `-ml16k-offload20.json`, `-ml16k-ttl2-reorder-mw5-offload20.json`)
set `max_model_len` to 16,368, the most that 1,024 blocks of 16 tokens allow (vLLM refused
16,384: "the estimated maximum model length is 16368"). Everything else is as in overnight-1.

## Stock check

Stock vLLM 0.31.0, `llama8b-awq-1024-ml16k.json`, `--agents 8 --workload-seed 1 --pause-seed 1
--like configs/longctx.json`, run from a fresh server with a 15-minute limit (`timeout 900`).
Script `results/lc-check.sh`, log `results/lc-check-a8.out` on the lab.

The run was killed at the limit (14:12:09 to 14:27:09), so no results file was written. The
server's counters at that point (started fresh; the only traffic was this run):

| | |
|---|---|
| Turns finished | 606 of 668 |
| Prompt tokens | 2,987,924 |
| Prefix-cache hits | 57,680 (1.9%) |
| Preemptions | 16 |
| Generated tokens | 49,182 |
| Requests running / waiting at the end | 0 / 0 |

The waiting line at A = 8 was not measured, so A was not chosen, and stock + offload and pin +
reorder + offload were not run.
