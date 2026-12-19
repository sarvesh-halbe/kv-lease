# Design decisions

One line per decision, with the reason. Newest at the bottom.

- Replay each agent job as its own asyncio task: many agents must be in flight at once, as on a shared deployment.
- No client-side connection cap: queueing must happen in the server, where we measure it, not in the client.
- Append the model's actual answer to the conversation: the next prompt then starts with exactly the tokens the server may still have cached.
- Start each job's filler text with a unique job and turn tag: jobs never share a prefix by accident and inflate hit rates.
- Force exact output lengths with `ignore_eos` and `min_tokens`, at temperature 0: output length follows the trace, not the model's choice to stop.
- Send the job id as `user` and `X-Session-Id`: a session-aware router can later group an agent's turns.
- Job completion time, including tool time, is the main metric: that is what an agent's user waits for.
- Also report serving time (job time minus tool time) and TTFT including queueing: they isolate what the server is responsible for.
- Nearest-rank percentiles: simple and well defined for the small samples of smoke runs.
- A fake OpenAI-compatible server as a test double: the replayer's timing and concurrency can be tested without a GPU.
- Pin nvcc to CUDA 13.0 in `constraints.txt` and set `CUDA_HOME` in the venv: FlashInfer's JIT fails when nvcc is newer than torch's CUDA runtime.
- Smoke-test on Qwen2.5-0.5B-Instruct: it loads fast and leaves GPU memory free while the harness is being built.
- Per-run prefix hit rate from `/metrics` counter differences, not the logged rate: the logged rate covers recent requests across runs.
- Prefix-cache hits are counted in tokens: that is how vLLM's counters count them, and it weights long prompts properly.
- Sample the waiting-request and KV-usage gauges about once a second: a gauge read only before and after misses what happened during the run.
- Keep the raw gauge samples in the results file: they are small and allow plotting over time later.
- Combine KV usage across engines with max, other metrics with sum: summing fractions is meaningless.
- One JSONL results file per run, with extra lines tagged by a `record` key: turn records, server metrics and run settings stay together, and old readers can skip the extras.
- Server settings live in run configs separate from workload traces: the same trace can be replayed against different servers.
- Launch vLLM from the run config with our own script and record a state file: a run can check that the server matches its config.
- Start vLLM in dev mode: `POST /reset_prefix_cache` only exists there.
- Reset the prefix cache before every run, retrying while blocks are held: hits must come only from the run's own traffic.
- Use a fresh random seed per run and warn on reuse: identical prompts would hit cache entries left by earlier runs.
- Warn if more than 5% of first-turn prompt tokens hit the cache: first turns are new, so a higher rate means the cache was not clean.
- Get per-request cached tokens with `--enable-prompt-tokens-details`: the first-turn check needs hits per request, not per server.
- Record the KV block count from the startup log (tokens divided by block size), cross-checked against vLLM's reported count: cache capacity varies between launches even at the same memory setting.
- Run the 8B model as a 4-bit AWQ checkpoint: fp16 weights alone (about 16 GB) do not fit on the 12 GB card.
- Cap `max_model_len` at 8192 for the 8B run: the full 131k context needs more KV cache than the card has, and the smoke trace's longest conversation is under 4k tokens.
- Pin the 8B KV cache to 1,024 blocks (16,384 tokens) with `num_gpu_blocks`: about 6 sessions of about 2.6k tokens each need about 975 blocks, so 1,024 holds them with little room to spare, under the 1,428 that fit at 0.85; a fixed count also keeps runs comparable, since the unpinned count changes with free memory at startup.
- Closed-loop arrivals for concurrency sweeps, with each agent starting its next job the moment the last finishes: the number of agents in flight is then set by N, not by an arrival rate and job lengths.
- Closed-loop agents pull from one shared queue of jobs, in a fixed order: a fast agent is never left idle while a slow one still has assigned work, so N agents stay in flight until the queue runs dry.
- Every N-agent workload holds the same 48 jobs from one workload seed, in the same queue order: each N does the same total work, and only the concurrency changes.
- N-agent job sizes copy the smoke trace's ranges and record them in each file: runs stay comparable with the smoke baseline, and any file can be remade exactly.
- All closed-loop agents start at t=0: simple and reproducible; varied job lengths spread the agents out after the first job.
- `run.py --agents N` generates the workload at run time and saves it next to the results: no workload files to keep in sync by hand, and every run still leaves an exact, replayable copy of what it ran.
- Separate workload seed (job shapes, default 1) from filler seed (prompt text, fresh per run): the same jobs run at every N, while no run reuses another's prompts.
