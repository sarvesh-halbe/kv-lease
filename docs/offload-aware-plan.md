# Offload-aware adaptive TTL: plan and prediction

Date: 2026-12-21. Written before any run of this change.

## The change

Fork branch `ttl-offload-aware` (from `ttl-adaptive` at `139152b`), commits `8ecc52e` and `bb3a36c`.

`--kv-pin-policy adaptive` picks each pin's T by weighing the time a pin saves the next turn, S,
against the waiting it causes. Until now S was always the recompute time, `c · L`. With CPU
offloading, a lost block that has a CPU copy is copied back, not recomputed. So now:

    S = r · L_cpu + c · (L − L_cpu)

- `c` is prefill seconds per token, fitted live from step times, as before.
- `r` is CPU→GPU copy seconds per token, measured live: the workers' copy time divided by bytes copied, times bytes per token. The workers time copies with CUDA events.
- `L_cpu` is the cached tokens whose blocks are in the CPU cache. A block counts if its copy is stored or still being stored. vLLM stores prompt blocks only, so the previous turn's output blocks still count at recompute cost.
- Until a copy has been timed, `r` is unknown and S stays `c · L`.

The new flag is `--kv-pin-benefit auto|recompute|reload`, run-config key `kv_pin_benefit`:
- `auto` is the default. It means reload when `--kv-offloading-size` is set, recompute otherwise.
- `reload` without offloading logs a warning and falls back to recompute.
- With `--kv-pin-policy fixed` the flag does nothing and logs a warning.

The cost side is unchanged. With our exponential pauses, the rule still pins either for `ttl_max` (4 s) or not at all.

Tests: 16 new ones, in `tests/v1/core/test_kv_pin_offload.py`. They run the real offloading
connector and CPU cache manager on the scheduler side. All 86 pin, reorder, adaptive and offload-aware
tests pass, and so do all 471 upstream offloading-connector tests. These ran on the Mac, in a
scratch venv with only vLLM's Python code (no compiled kernels). Some tests in `test_scheduler.py`
and `test_offloading_connector.py` fail there, but exactly the same ones fail on unchanged
`ttl-adaptive`: they need model files the Mac doesn't have.

## Configs

| Config | Run config (`configs/runs/`) | Server |
|---|---|---|
| Stock + offload | `llama8b-awq-1024-offload20.json` | stock vLLM, `--kv-offloading-size 20` |
| Adaptive + reorder + offload (auto) | `llama8b-awq-1024-adaptive-reorder-mw5-offload20.json` (new) | fork, `--kv-pin-policy adaptive --kv-pin-ttl-max 4.0 --kv-pin-benefit auto --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |
| Pin + reorder + offload (T = 2) | `llama8b-awq-1024-ttl2-reorder-mw5-offload20.json` | fork, `--kv-pin-ttl 2.0 --kv-reorder --kv-reorder-max-wait 5.0 --kv-offloading-size 20` |

The run grid is A = 12 and 16, pause seeds 1–3, workload seed 1, exponential pauses: 18 measured runs.

## Prediction

Method: the router simulator from branch `router` (`kvlease/sim/router_sim.py`, one instance,
8B timing). With no tuning, it came within 6.2% of overnight-1's job times. I added the adaptive rule
as the fork computes it:
- At turn end, walk the waiting queue in order to get W and D.
- Compute S from the formula above, with r = 1.15e-5 s/token (about 11 GB/s) and c = 1.94e-4 s/token, so copying back is about 17× cheaper than recomputing.
- Pin for 4 s if S ≥ 1.47 s × W · min(M, D)/B; otherwise don't pin.

The script is a throwaway and is not committed.

Job time mean, s, mean of pause seeds 1–3 (min to max), and the change vs stock + offload:

| | A = 12 | vs stock + offload | A = 16 | vs stock + offload |
|---|---|---|---|---|
| Stock + offload | 17.23 (16.91 to 17.83) | – | 21.53 (21.26 to 22.00) | – |
| Adaptive + reorder + offload (auto) | 17.91 (17.65 to 18.34) | +4.0% | 21.57 (21.10 to 22.11) | +0.2% |
| Pin + reorder + offload (T = 2) | 21.67 (21.64 to 21.70) | +25.8% | 27.72 (26.94 to 28.37) | +28.7% |
| *Not run: adaptive + reorder + offload, recompute benefit* | 18.85 | +9.4% | 21.81 | +1.3% |

The simulator ran low on the configs we have measured. Stock + offload measured 18.23 s at A = 12
and 23.18 s at A = 16; T = 2 + offload measured 30.55 s at A = 16 (+32% vs stock + offload). Those
are 5–9% above the simulator. So I predict the gaps, not the absolute times.

What I predict:

1. **The new adaptive roughly ties stock + offload.** At A = 16 it is within ±2%. At A = 12 it is
   about 4% slower; anywhere from +1% to +7% would match the prediction. It will not beat stock + offload.
2. **It clearly beats T = 2 + offload:** 15–20% lower job time at both A, from far fewer idle pins.
3. **It pins rarely**:
   - At A = 12, about 57 pins and 135 skips per run.
   - At A = 16, about 22 pins and 170 skips.
   - Created + skipped = 192 per run.
   - Every chosen T is 4.0 s: with exponential pauses, the rule pins for the full 4 s or not at all.
4. **Hit rate.** GPU + CPU hit rate is within 1 point of stock + offload (about 75%). The GPU-only hit
   rate is a little higher at A = 12 (about 24% vs 16%).
5. **Reload speed.** Measured as `offload_load_s / offload_load_bytes × 131,072` bytes per token, it
   is near 1.15e-5 s/token. If copies are much slower, for example because `cudaHostRegister`
   failed, the new adaptive pins more and drifts toward the recompute row.

Why A = 12 still loses: a turn often ends with nobody waiting for memory. Then the cost term is zero
and the rule pins for the full 4 s, while a queue builds behind the pin. That is a property of the
cost side, which this change leaves alone. The prediction is wrong if the new adaptive is more than
7% slower than stock + offload at A = 12, or not at least 10% faster than T = 2 at both A.
