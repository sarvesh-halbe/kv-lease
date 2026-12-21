# Related work: routing agent jobs by where their KV cache is

Checked 2026-12-21. Every link below was opened. "Read" means the paper's routing sections, the
project's docs or the router's source, not a full reproduction. Preprints and docs change, so check
again before submitting anything.

## Our idea

A router in front of separate vLLM instances. For each turn of an agent job it scores every instance
by the recompute its cached copy would save (on the GPU, in CPU RAM, or nowhere) minus the expected
queueing delay, and it uses how long the job's KV pin has left to live.

## Short answer

Most of this exists. Cache tier, load, queueing delay, recompute cost, sessions and agent pauses are
all used by published routers. **We found no router that uses the remaining lifetime of a pin the
engine enforces.** That is one narrow signal, and we have not yet shown that it helps.

## Closest work

| System | What it does | Routing signal | How close |
|---|---|---|---|
| [SAGA](https://arxiv.org/abs/2605.00528) (2026) | Cluster scheduler for agent workflows, with a TTL per tool type | Session's worker if it still holds the cache and its load is under 0.8, else least loaded; idle workers steal sessions and move their KV | **Very close.** TTL and session routing in one system, but the router only asks "still cached?", not how long is left. GPU only: CPU swap is discussed and left out |
| [TAO](https://arxiv.org/abs/2610.37230) (2026) | Chooses which agent sessions to admit and on which node, jointly | Cached tokens per node, discounted by age (10 s half-life); tool readiness; token count | **Very close.** Cache credit decays with time, but by a fixed half-life since last seen, not a real expiry. No queueing-delay term |
| [Prefix-Route](https://github.com/varunvarmaakhil-lgtm/Prefix-Route) (PCDS 2026) | Studies when eviction-aware routing pays off for agents | Estimated TTFT: queued prefill plus this request's uncached tokens, with a copy of each replica's LRU to guess evictions | **Very close** to our score. It guesses eviction from capacity; no pins or TTL. Multi-replica results are simulated |
| [Tandem](https://arxiv.org/abs/2612.14344) (Dec 2026) | Router and instance schedulers share one ordering rule; shared CPU KV pool | Uncached work that will run ahead of the request on each instance | **Close.** Notes that a request can lose its cache while it queues. Uses program state, not return times or TTL |
| [SMetric](https://arxiv.org/abs/2607.08565) (2026) | Balances sessions, not requests | Stay on the instance with the highest local hit if it can meet the TTFT target, else least loaded; global CPU tier | **Close.** Cache against queueing, with tiers. No TTL |
| [Continuum](https://arxiv.org/abs/2511.02230) (2025, v7 Sep 2026) | Pins KV with a TTL inside one engine; our pin design follows it | Its distributed test uses "a simple session-aware routing", with no further detail | **Parent work.** TTL is not described as a routing input |

## Production routers

| System | What it does | Routing signal | How close |
|---|---|---|---|
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts) | KV-aware router fed by engine events | Uncached prefill + decode load; credit for GPU, [host (0.75), disk](https://docs.nvidia.com/dynamo/reference/components/frontend-configuration) and shared cache; optional session affinity | **Close.** Already weighs tier against load. v1.0 docs had [TTL pinning](https://docs.nvidia.com/dynamo/v1.0.1/user-guides/agents) next to this router; [v1.7.1](https://docs.nvidia.com/dynamo/v1.7.1/digest/agentic-inference) says it is not supported and names a per-block "TTL lease" across the cluster as something it lacks |
| [llm-d](https://github.com/llm-d/llm-d/blob/main/docs/architecture/kv-management/kv-indexer.md) | Kubernetes router with pluggable scorers | Prefix match by tier ([GPU 1.0, CPU 0.8](https://github.com/llm-d/llm-d-kv-cache/blob/main/pkg/kvcache/backend.go)), load, predicted latency, sessions; a [ThunderAgent plugin](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/thunderagent/README.md) | **Close.** Tier-aware and agent-aware. TTLs on router hints and session state are bookkeeping, not pin lifetimes |
| [Ray Serve LLM](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-aware-routing.html) | KV-aware router, configured through Dynamo's router settings | Remaining prefill + load; less credit for CPU blocks; session pinning by default | **Close.** Same signals as Dynamo |
| [vLLM production-stack](https://github.com/vllm-project/production-stack/blob/main/src/vllm_router/routers/routing_logic.py) | vLLM's reference router | Round-robin, session hash, prefix, LMCache lookup; `loadaware`: matched share − beta × relative load | **Medium.** Cache minus load, but the score has no tier, delay or TTL |
| [SGLang gateway](https://sgl-project.github.io/_sources/advanced_features/sgl_model_gateway.md) | Cache-aware by default | Router-side prefix tree; switches to load balancing past set thresholds | **Medium.** Prefix and load only |
| [LMCache controller](https://docs.lmcache.ai/kv_cache_management/index.html) | Tracks KV across instances; not a router itself | [Lookup](https://docs.lmcache.ai/kv_cache_management/lookup.html) returns instance, location (such as CPU) and matched length; also pin and move | **A building block.** These docs cover a mode now marked deprecated |

## Other papers

| System | What it does | Routing signal | How close |
|---|---|---|---|
| [Mooncake](https://arxiv.org/abs/2407.00079) (2024) | Serving built around a shared KV store | Lowest estimated TTFT: queue + KV transfer + prefill | **Close** on the cost model, two years earlier. No sessions or TTL |
| [MemServe](https://arxiv.org/abs/2406.17565) (2024) | Shared memory pool with a global scheduler | Longest prefix in router-side trees whose records expire after a TTL, commonly minutes | **Medium.** A TTL in the router, but it is a guess that a record is stale, not a pin the engine keeps |
| [Preble](https://arxiv.org/abs/2407.00023) (2024) | Early distributed prompt-sharing scheduler | Reuse if the cached part exceeds the rest, else lowest load + eviction cost + prefill, in GPU time | **Medium.** No tiers or TTL |
| [Evolving Infra](https://arxiv.org/abs/2611.12304) (Nov 2026) | Agent serving with separate prefill and decode | Lowest predicted TTFT, including queue and the part of a KV fetch that outlasts it | **Close** on the cost model. No TTL |
| [ThunderAgent](https://arxiv.org/abs/2602.13692) (ICML 2026) | Pauses and resumes whole agent programs | Resumes on the node with most free capacity; idle programs' memory demand decays with time | **Medium.** The decay controls pausing, not a choice by remaining lifetime |
| [MORI](https://arxiv.org/abs/2606.00866) (2026) | Moves idle programs' KV from GPU to CPU | Sticky to the replica holding the KV; load balancing by idleness is only suggested | **Medium.** Tier and idleness inside an instance |
| [Episod](https://arxiv.org/abs/2612.22988) (2026) | Session-sticky gateway | Consistent hash of session or prefix | **Low.** A baseline, not a competitor |

## Proposals that could close the gap

- [llm-d #2584](https://github.com/llm-d/llm-d/issues/2584) (open): sessions pinned with a TTL that heartbeats extend, plus program affinity. The two are listed separately; routing by time left is not mentioned.
- [llm-d-router #5331](https://github.com/llm-d/llm-d-router/issues/5331) (open): move KV between tiers using predicted tool time.
- [vLLM #37003](https://github.com/vllm-project/vllm/issues/37003) and [#59708](https://github.com/vllm-project/vllm/issues/59708) (open): retention priorities with a duration, set by the orchestrator.
- [Dynamo PR #17093](https://github.com/ai-dynamo/dynamo/pull/17093) (open): router policies can pin a session's KV in Mooncake with a TTL. A router that sets the TTL also knows when it ends, so this could reach our idea quickly.

## Verdict

**Not new, and we should not claim it:**

- routing by cache overlap against load, or by estimated TTFT (Preble, Mooncake, Dynamo, SMetric)
- giving GPU and CPU copies different credit (Dynamo, llm-d, Ray)
- session-aware or agent-aware routing (SAGA, SMetric, Tandem, TAO)
- KV pins with a TTL (Continuum), or TTL and session routing in one system (SAGA)
- discounting cached state by age when placing sessions (TAO)
- expecting cached blocks to be evicted when routing (Prefix-Route)
- expiring the router's own cache records on a TTL (MemServe, and Dynamo's
  [`--router-ttl-secs`](https://docs.nvidia.com/dynamo/reference/components/frontend-configuration) when it runs without engine events)

**Possibly new:** using the actual remaining lifetime of a pin the engine enforces as a routing input. It can tell a router two things:

1. whether this job's blocks are protected while the request queues;
2. when the pins on a busy instance will release memory, which bounds how long a new request waits there.

The second looks like the stronger idea. At the moment of routing, the first mostly repeats "is it cached?".

**Main risk:** it may not matter. With CPU offload a lost pin costs a cheap reload, not a recompute.
In `runs/overnight-1.md` at A = 12, stock + offload gained 0.268 jobs/s over stock, and pin + reorder +
offload gained 0.237. If pins do not help inside one instance, their lifetime is unlikely to help a router.

### Wording we can use now

> We study whether the remaining lifetime of time-limited KV-cache pins is a useful signal for routing
> multi-turn agent jobs across LLM serving instances. Existing routers already combine cache overlap,
> memory tier, load and session identity. Among the systems we reviewed (December 2026), we found none
> that documents using the remaining lifetime of an engine-enforced pin as a routing input.

### Wording only if the experiments support it

> Adding remaining pin lifetime to a tier-aware and queue-aware routing score improved [metric] by [X]
> over the same score without it, on [workload and setup].

### Do not say

"First KV-aware / tier-aware / agent-aware / TTL-aware router", "novel cost model", or "no prior work".
"TTL-aware" alone is unsafe because SAGA's router checks a cache that a TTL manages, and MemServe's
router expires its records on one.

## Limits of this search

- Closed-source routers, and code that differs from its docs, are not covered.
- SAGA, TAO, SMetric, Evolving Infra and Tandem were read as papers only; their code may use more signals.
- Continuum's router code was not found, so "session-sticky" is our reading of one sentence.
