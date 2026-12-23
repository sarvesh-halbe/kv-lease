#!/bin/bash
# Ablation: stock, pin only, reorder only, pin + reorder at A=8 (T=1) and A=12 (T=0.5),
# pause seeds 1-3. Warm-up (A=8, default pauses) after every server start.
# Leaves the stock server running at the end, whatever happens.
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease
R=configs/runs
STOCK=$R/llama8b-awq-1024.json
log() { echo "=== $* $(date +%T)"; }

gpu_free() {
  for i in $(seq 1 30); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    echo "GPU busy: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
    sleep 60
  done
  return 1
}
stop_ours() { [ -f results/server-8000.json ] && python -m kvlease.bench.serve $STOCK --stop; sleep 3; }
start() {
  gpu_free || { log "GPU not free after 30 min, not starting $1"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  head -2 results/serve-last.out | cut -c1-250
  grep "num_gpu_blocks_override\|GPU KV cache size" \
    $(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])") | cut -c60-200
}
finish() { log "restoring stock server"; stop_ours; start $STOCK && log "stock server up" || log "stock server NOT started"; }
trap finish EXIT

# server config | label | cells "A" list
segment() {
  local cfg=$1 label=$2 fork=$3; shift 3
  log "start $label ($cfg)"
  stop_ours
  start $cfg || exit 1
  if [ "$fork" = 1 ] && ! curl -s localhost:8000/metrics | grep -q "^vllm:kv_reorder_moved_total"; then
    log "fork has no reorder counters; stopping"; exit 1
  fi
  log "$label warm-up (not measured)"
  python -m kvlease.bench.run $cfg --agents 8 --workload-seed 1 --out results/abl-$label-warmup.jsonl 2>&1 \
    | grep "errors\|hit rate" || log "warm-up failed"
  for P in 1 2 3; do
    for A in "$@"; do
      log "$label A=$A pause seed $P"
      python -m kvlease.bench.run $cfg --agents $A --workload-seed 1 --pause-seed $P \
        --out results/abl-$label-a$A-p$P.jsonl 2>&1 \
        | grep "generated\|errors\|hit rate\|KV pins\|pinned blocks\|queue\|TTFT\|Error" \
        || log "run $label A=$A p$P FAILED"
    done
  done
}

segment $STOCK stock 0 8 12
segment $R/llama8b-awq-1024-ttl1.json pin-t1 1 8
segment $R/llama8b-awq-1024-ttl1-reorder.json pinreorder-t1 1 8
segment $R/llama8b-awq-1024-ttl0.5.json pin-t0.5 1 12
segment $R/llama8b-awq-1024-ttl0.5-reorder.json pinreorder-t0.5 1 12
segment $R/llama8b-awq-1024-ttl0-reorder.json reorder 1 8 12
log "ablation done"
