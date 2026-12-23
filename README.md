# kv-lease

I studied when an LLM server should hold a paused agent's KV cache, and for how long, on one 12 GB
GPU with a modified vLLM 0.31.0. The tables, limits and setup for every experiment are in
[docs/results.md](docs/results.md).

## Holding a paused agent's cache helps, until you add CPU offload

With 12 agents on an 8B model, pinning each agent's cache for 2 s and putting its next request first
in the queue cut job time by 26.7% against stock vLLM. Stock vLLM's CPU offload with 20 GiB cut job
time by 46.0% on its own, and fixed pins on top of offload made jobs slower unless the CPU cache was
only 2 GiB. Reloading a history from CPU memory was 8 to 27 times faster than recomputing it, depending on
history length, so a GPU pin
saves little once a CPU copy exists.

![Throughput vs concurrent agents for stock vLLM, fixed T = 2 s pins with reorder, and stock vLLM with 20 GiB CPU offload](docs/plots/agents.png)

*Stock throughput falls from 0.423 jobs/s at 6 agents to 0.332 at 12. Pins (T = 2 s) with reorder
hold 0.440–0.458 up to 16 agents, and 20 GiB of CPU offload reaches 0.600–0.624. 8B model, 1,024 KV
blocks, pause seeds 1–3 ([overnight-1](docs/runs/overnight-1.md),
[offload-highload](docs/runs/offload-highload.md)).*

## Agents lose their cache while they wait for tools

After each turn an agent calls a tool, waits (1.47 s on average in my workload), and sends a prompt
that repeats its whole history. While it waits, stock vLLM may give its KV blocks to other agents,
and the next turn recomputes the history.

```mermaid
flowchart LR
  subgraph kept["Cache kept"]
    direction LR
    k1["Turn 1"] --> k2["Tool pause<br/>KV blocks stay on the GPU"] --> k3["Turn 2: cache hit<br/>31 ms to first token"]
  end
  subgraph evicted["Cache evicted"]
    direction LR
    e1["Turn 1"] --> e2["Tool pause<br/>other agents take the blocks"] --> e3["Turn 2: recompute<br/>849 ms to first token"]
  end
```

*One agent's pause, schematic. First-token times are for a 4,096-token history on an idle server
([reload-bench](docs/runs/reload-bench.md)).*

As I added agents to a 16,384-token cache, the hit rate fell from 50.2% at 8 agents to 8.1% at 12,
and throughput fell from 0.422 jobs/s at 6 agents to 0.339 at 12
([m3-sweep-1](docs/runs/m3-sweep-1.md)). The 0.332 in the plot above comes from a separate sweep
with different pauses ([overnight-1](docs/runs/overnight-1.md)).

## The question: when is it worth holding an agent's cache, and for how long?

A held cache saves the next turn a recompute, but the memory sits idle while others wait for it.

## What I built: scheduler changes in a vLLM fork, a traffic generator and a router

```mermaid
flowchart LR
  gen["Traffic generator<br/>(ours)"] --> router["Router in the client<br/>(ours)"] --> sched
  subgraph vllm["vLLM 0.31.0 server"]
    sched["Scheduler<br/>CHANGED: TTL pins, reorder with max wait,<br/>adaptive TTL, queueing term,<br/>offload-aware benefit"]
    gpu["GPU KV cache<br/>(stock)"]
    cpu["CPU KV cache<br/>(stock, plus a read-only lookup)"]
  end
  sched -- "allocate, hold, free" --> gpu
  gpu -- "store copies" --> cpu
  cpu -- "reload on a hit" --> gpu
  sched -. "CPU copy exists?" .-> cpu
  classDef ours stroke-width:3px,stroke-dasharray:6 4
  class gen,router,sched ours
```

*Dashed boxes are code I wrote or changed; solid boxes are stock vLLM 0.31.0. The fork,
`sarvesh-halbe/vllm-kvlease`, is private.*

When a turn finishes, the scheduler pins the job's KV blocks for T seconds. The pin ends when T runs
out, when the job's next turn finishes, or under memory pressure. The pin design follows
[PAPER CREDIT]. A queue reorder schedules requests from pinned jobs first, with a max wait so others
don't starve. An adaptive policy picks T between 0 and 4 s per turn by weighing the recompute it saves
against the cost of holding memory. A queueing term adds to that saving the recent queue wait of
returning turns that had no pin. The offload-aware version prices a lost block as a CPU reload when
a CPU copy exists. The traffic generator runs a fixed number of closed-loop agents over 48
multi-turn jobs against a real server. For several servers, I wrote a routing simulator and a client
router.

## Results

### Pins and the queue reorder work better together

At 12 agents, pins alone cut job time by 5.8%, reorder alone by 1.9%, and both together by 14.1%
([ablation-1](docs/runs/ablation-1.md)). Two sweeps disagree on the best fixed T
([results, section 8](docs/results.md#8-number-check-and-disagreements)).

![Throughput of stock, pin only, reorder only and pin + reorder at A = 8 and A = 12](docs/plots/ablation.png)

*Pin + reorder gives the highest throughput: 0.442 jobs/s vs 0.410 for stock at 8 agents (T = 1 s),
and 0.382 vs 0.334 at 12 (T = 0.5 s). Reorder alone does nothing at 8 agents. 8B model, no offload,
pause seeds 1–3 ([ablation-1](docs/runs/ablation-1.md)).*

The reorder has a cost. At 12 agents with no max wait, pin + reorder (T = 0.5 s) raised the longest
time to first token by 14.3 s over stock ([ablation-1](docs/runs/ablation-1.md)), and adaptive +
reorder raised it by 15.0 s. With a 5 s max wait, adaptive + reorder raised it by only 1.6 s
([overnight-1](docs/runs/overnight-1.md)).

### Counting queue wait made the adaptive policy pin enough

Without the queueing term, the adaptive policy pinned only 73 and 30 of 192 turns at 12 and 16
agents ([overnight-1](docs/runs/overnight-1.md)). With the term on, adaptive + reorder pinned 189
and 127, and cut job time against stock by 29.7% and 20.9%, against 12.3% and 7.3% with the term off
([adaptive-queue-1](docs/runs/adaptive-queue-1.md)). It beat the term off in every seed at both
loads.

![Mean job time of stock, fixed T = 2 s + reorder, and adaptive + reorder with the queueing term off and on, at A = 12 and A = 16](docs/plots/queue.png)

*At 12 agents the term on averages 23.7 s per job, against 24.7 s for fixed T = 2 s + reorder and
33.8 s for stock. At 16 agents it averages 35.1 s, against 32.0 s and 44.4 s. 8B model, no offload,
pause seeds 1–3 ([adaptive-queue-1](docs/runs/adaptive-queue-1.md)).*

My prediction missed at 12 agents: I expected the term to land between term off and fixed T = 2 s,
and it beat both. At 16 agents it was 9.8% slower than T = 2 s. With no max wait, the longest time
to first token rose by 12.3 s at 12 agents and 20.6 s at 16 over stock, and the longest queue wait
reached 16.5 s and 27.3 s. I have not tested the term with CPU offload.

### With CPU offload, pins helped only when the CPU cache was too small

At 12 agents, fixed pins with reorder and offload cut job time by 12.3% against offload alone with a
2 GiB CPU cache, and made it 10.6–17.2% longer from 4 GiB up
([offload-pressure](docs/runs/offload-pressure.md)). Pins also lost to offload alone at higher load
([offload-highload](docs/runs/offload-highload.md)) and with longer conversations
([offload-longctx](docs/runs/offload-longctx.md)). The offload-aware adaptive did not clearly beat
offload alone either ([offload-aware-1](docs/runs/offload-aware-1.md)).

![Throughput vs CPU offload size at A = 12 for stock, stock + offload, pin + reorder + offload, and adaptive + reorder + offload](docs/plots/offload.png)

*At 12 agents, offload alone rises from 0.374 jobs/s at 2 GiB to 0.602 at 8 GiB. Pins (T = 2 s) with
reorder are higher only at 2 GiB (0.418) and level off near 0.51. 8B model, pause seeds 1–3
([offload-pressure](docs/runs/offload-pressure.md)).*

### Why: a CPU reload is 8 to 27 times faster than a recompute

Once a CPU copy exists, losing the GPU copy costs a reload, not a recompute.

![Time to first token vs history length for a GPU hit, a CPU reload and a cold prefill](docs/plots/reload.png)

*A 15,399-token history reloads from the CPU in 141 ms and recomputes in 3,867 ms. Stock vLLM 0.31.0,
8B model, one request at a time, median of 5 repeats ([reload-bench](docs/runs/reload-bench.md)).*

### Routing by a pin's remaining TTL did not help

In simulation, routing by a pin's remaining TTL reached my 2% bar in none of 324 cells, so I didn't
build it in vLLM ([router-sim](docs/router-sim.md)). On two real servers, sticky routing cut job time
by about 18% against round-robin at 16 agents, and the gap nearly closed at 24
([router-check-1](docs/runs/router-check-1.md)). Most of these signals already appear in other
routers ([related work](docs/related-work.md)).

## Limits: one small GPU, small models, synthetic traffic, few seeds

Everything ran on one shared 12 GB RTX 4070 Ti with the KV cache capped at 1,024 blocks, using 8B
and 3B quantized models. The traffic is synthetic, from one workload seed. Most comparisons use
three pause seeds, and the TTL sweeps used none. The routing check put two servers on one GPU.
[Results, section 8](docs/results.md#8-number-check-and-disagreements) lists every disagreement
between sources and every missed prediction.

## How to reproduce

Setup, fork commits and seeds are in
[results, section 9](docs/results.md#9-setup-and-how-to-reproduce). A single run on the GPU machine:

```bash
pip install -e .[plots]
python -m kvlease.bench.serve configs/runs/llama8b-awq-1024.json
python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents 12 --workload-seed 1 \
  --pause-seed 1 --out results/stock-a12-p1.jsonl
python -m kvlease.bench.serve configs/runs/llama8b-awq-1024.json --stop
python -m kvlease.bench.plot_results --results results --out docs/plots
```

Configs that use the fork name its venv in their `venv` key.
