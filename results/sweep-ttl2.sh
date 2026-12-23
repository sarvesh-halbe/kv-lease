#!/bin/bash
# Overnight TTL sweep 2: T = 0.5 1 2 4, A = 4 6 8 12 16, 3 runs each, warm-up after every start.
# Leaves the stock server running at the end, whatever happens.
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease
STOCK=configs/runs/llama8b-awq-1024.json
log() { echo "=== $* $(date +%T)"; }

gpu_free() {  # wait up to 30 min for no compute processes on the GPU
  for i in $(seq 1 30); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    echo "GPU busy: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
    sleep 60
  done
  return 1
}

stop_ours() {  # stop the server serve.py started on port 8000, if any
  [ -f results/server-8000.json ] && python -m kvlease.bench.serve $STOCK --stop
  sleep 3
}

start() {  # start the server for config $1
  gpu_free || { log "GPU not free after 30 min, not starting $1"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  head -2 results/serve-last.out
  grep "num_gpu_blocks_override\|GPU KV cache size" \
    $(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])") | cut -c60-200
}

finish() {
  log "restoring stock server"
  stop_ours
  start $STOCK && log "stock server up" || log "stock server NOT started"
}
trap finish EXIT

for T in 0.5 1 2 4; do
  cfg=configs/runs/llama8b-awq-1024-ttl$T.json
  log "T=$T restart"
  stop_ours
  start $cfg || exit 1
  if ! curl -s localhost:8000/metrics | grep -q "^vllm:kv_pin_hit_tokens_total"; then
    log "fork has no kv_pin_hit_tokens counter; stopping"; exit 1
  fi
  log "T=$T warm-up (not measured)"
  python -m kvlease.bench.run $cfg --agents 8 --workload-seed 1 --out results/ttl$T-warmup2.jsonl 2>&1 \
    | grep "errors\|hit rate" || log "warm-up failed"
  for R in 1 2 3; do
    for A in 4 6 8 12 16; do
      log "T=$T A=$A r$R"
      python -m kvlease.bench.run $cfg --agents $A --workload-seed 1 \
        --out results/ttl$T-a$A-r$R.jsonl 2>&1 | grep "errors\|hit rate\|KV pins\|pinned blocks\|Error" \
        || log "run T=$T A=$A r$R FAILED"
    done
  done
done
log "sweep done"
