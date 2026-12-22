# CPU offload handoff

Branch `cpu-offload`, 2026-12-20. Not run on the GPU yet.

## Flag

`--kv-offloading-size 20` (GiB) turns on vLLM 0.31.0's built-in CPU offloading, in stock and in our
fork. No extra packages, no LMCache. In a run config it is `"kv_offloading_size": 20`.

A KV block is 2 MiB, so 20 GiB holds 10,240 blocks. One A = 12 run makes about 8,222 distinct prompt
blocks (16.1 GiB), so the CPU copy should not evict during a run. It lives in `/dev/shm`.
`run.py` empties it before every run, along with the GPU prefix cache.

## Configs

- Stock + offload: `configs/runs/llama8b-awq-1024-offload20.json`
- Pin + reorder + offload: `configs/runs/llama8b-awq-1024-ttl0.5-reorder-offload20.json`

Each differs from its base config only in the name and `kv_offloading_size`.

## Reading results

Compare `total_hit_rate` (GPU + CPU), not `prefix_cache_hit_rate`: that one counts GPU hits only and
can fall when offloading is on. `plots.py` plots `total_hit_rate` for offload runs and labels those lines "(GPU + CPU)".

`offload_store_bytes` and `offload_load_bytes` are the bytes copied to the CPU and back. With
offloading, the longest queue wait includes time spent loading from the CPU, and `kv_reorder_moved`
can count a little high.

## The check

Needs the GPU, about 6 minutes. Stop the server on port 8000 first.

```bash
C=configs/runs/llama8b-awq-1024-offload20.json
python -m kvlease.bench.serve $C
python -m kvlease.bench.run $C --agents 8 --workload-seed 1 --out results/offload-warmup.jsonl
python -m kvlease.bench.run $C --agents 12 --workload-seed 1 --pause-seed 1 --out results/offload-a12-p1.jsonl
python -m kvlease.bench.check_offload results/abl-stock-a12-p1.jsonl results/offload-a12-p1.jsonl
python -m kvlease.bench.serve $C --stop
```

`results/abl-stock-a12-p1.jsonl` is the stock run from ablation 1 (hit rate 8.1%), in the lab's
`~/kv-lease`. `check_offload.py` passes if both runs used the same jobs and pauses, no job failed, KV
was copied both ways, and the total hit rate is above stock's. Also look for
`cudaHostRegister failed` in the server log: offloading still works then, but copies are slower.

## Don't combine adaptive with offload

`--kv-pin-policy adaptive` assumes a lost block must be recomputed. With offloading it is usually
copied back from the CPU, which should be much cheaper, so adaptive would overvalue pins. Nothing in
the code stops you from setting both. Use offload with stock or a fixed `kv_pin_ttl`.

Update: fork branch `ttl-offload-aware` adds `--kv-pin-benefit`. With offloading on, its default
(`auto`) prices blocks that have a CPU copy at the copy-back time instead. See `offload-aware-plan.md`.

## Merging into ttl-pin

Tried against `ttl-pin` at `f66c60a`. `replay.py` and `run.py` merge on their own. Three files conflict,
and in each the answer is to keep both sides:

- `kvlease/bench/server_metrics.py`: keep the longer `PIN` (with `kv_pin_skipped_cost`), `CHOSEN_TTL`,
  `_LE` and `OFFLOAD`; in `diff()`, keep both the offload lines and the `kv_pin_chosen_ttl` line.
- `kvlease/bench/serve.py`: `FORK_KEYS` needs `kv_offloading_size`, `kv_pin_policy` and
  `kv_pin_ttl_max`.
- `tests/test_server_metrics.py`: the expected stock delta needs `PIN + OFFLOAD`, `cpu_hits` and
  `kv_pin_chosen_ttl`.

## Tested so far

- The harness tests pass, on this branch and on a trial merge resolved as above.
- Pin, reorder and offload together ran 150 random workloads through the real scheduler and CPU cache
  manager, on the CPU with simulated copies: no corrupted blocks, leaks or stalls. That script was
  throwaway and is not in the repo.
- Not tested: real GPU copies, and any speedup.
