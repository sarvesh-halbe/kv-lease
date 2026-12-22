# Reload microbenchmark: TTFT from the GPU cache, from the CPU copy, and cold

Date: 2026-12-21, 14:28 to 14:31

One long prompt per measurement, three cases, three history lengths, 5 repeats each. Numbers
only.

## Setup

| | |
|---|---|
| Model, GPU | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` on 1x RTX 4070 Ti 12 GB |
| Server | stock vLLM 0.31.0 in `~/kvlease-env`, `configs/runs/llama8b-awq-1024-ml16k-offload20.json` |
| Server command | `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --port 8000 --gpu-memory-utilization 0.85 --enable-prompt-tokens-details --max-model-len 16368 --num-gpu-blocks-override 1024 --kv-offloading-size 20` |
| KV cache | 1,024 blocks of 16 tokens (16,384 tokens) on the GPU; 20 GiB CPU copy |
| `max_model_len` | 16,368 instead of 8,192, so a 15k-token prompt fits (the most 1,024 blocks allow) |
| Script | `python -m kvlease.bench.reload_bench --lengths 1024 4096 15360 --repeats 5 --out results/reload-bench.jsonl` (`results/reload-bench.sh`, log `results/reload-bench.out`) |
| kv-lease | branch `ttl-pin` at `ad93546` |

Each repeat, for one length:

1. Reset the GPU prefix cache and the CPU copy.
2. **Cold:** send a fresh prompt of that length (filler text, its own tag, so it shares no
   prefix with anything sent before except the chat-template header).
3. **GPU hit:** send the same prompt again at once.
4. Send 28,000 tokens of unrelated filler prompts, 4 requests of about 7,000 tokens, one after
   another. The GPU cache holds 16,384 tokens.
5. **CPU reload:** send the prompt a third time. The run checks that
   `vllm:kv_offload_load_bytes_total` moved for this request. It moved in all 15 repeats.

Every request is one chat message with `max_tokens` 1, streamed. TTFT is request sent to first
token, client side. Prompt lengths are calibrated with `/tokenize`. The server log has 0
`cudaHostRegister failed` lines.

On every reload, 16 tokens (the first block, the chat-template header that the fillers share)
were GPU hits and the rest were CPU hits. Reload GiB/s is the request's
`kv_offload_load_bytes` / `kv_offload_load_time` from `/metrics`. Recompute tokens/s is prompt
tokens / cold TTFT, so it includes the request's fixed overhead.

## Results

Median (min to max) over 5 repeats:

| History (prompt tokens) | GPU hit TTFT (ms) | CPU reload TTFT (ms) | Cold TTFT (ms) | Reload / cold | GPU hit / cold |
|---|---|---|---|---|---|
| 1,025 | 18.1 (17.4 to 20.2) | 26.9 (26.3 to 28.3) | 212 (210 to 221) | 0.127 | 0.085 |
| 4,096 | 31.3 (28.3 to 32.2) | 51.8 (48.4 to 52.5) | 849 (847 to 851) | 0.061 | 0.037 |
| 15,399 | 54.0 (52.1 to 58.3) | 141.1 (137.3 to 146.7) | 3,867 (3,864 to 3,867) | 0.036 | 0.014 |

Ratios are of the medians.

| History (prompt tokens) | Reloaded per request (GiB) | CPU hit tokens | Reload GiB/s | Load time per request (ms) | Recompute tokens/s | Reload s/token |
|---|---|---|---|---|---|---|
| 1,025 | 0.123 | 1,008 | 22.3 (22.0 to 22.4) | 5.5 (5.5 to 5.6) | 4,843 (4,648 to 4,871) | 5.46e-06 (5.45e-06 to 5.56e-06) |
| 4,096 | 0.498 | 4,080 | 22.1 (22.1 to 22.5) | 22.5 (22.1 to 22.5) | 4,822 (4,813 to 4,836) | 5.51e-06 (5.42e-06 to 5.51e-06) |
| 15,399 | 1.877 | 15,376 | 23.1 (22.7 to 24.4) | 81.1 (76.8 to 82.7) | 3,982 (3,982 to 3,986) | 5.28e-06 (5.00e-06 to 5.38e-06) |

Reload s/token is load seconds / CPU hit tokens. GiB is 2^30 bytes; one token of this model's KV
cache is 131,072 bytes.

## Files

On the lab: `results/reload-bench.jsonl` (one line per measurement, with the `/metrics` deltas
for each reload, then a summary line), `results/reload-bench.out`.
