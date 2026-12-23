#!/bin/bash
# High-load offload: A=16 and 24, exp pauses, pause seeds 1-3, offload 20 GiB.
# Configs: stock, stock + offload, pin + reorder + offload (T=2 and T=4, max-wait 5 s).
# One server start and one A=8 warm-up (default pauses) per config, then for P in 1..3 both A.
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
  grep "GPU KV cache size" $(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])") | cut -c60-200
}
finish() { log "restoring stock server"; stop_ours; start $STOCK && log "stock server up" || log "stock server NOT started"; }
trap finish EXIT
FILTER="errors\|hit rate\|KV pins\|queue\|TTFT\|CPU offload\|Error"
measure() {  # cfg label A P
  log "$2 A=$3 pause seed $4"
  python -m kvlease.bench.run $1 --agents $3 --workload-seed 1 --pause-seed $4 \
    --out results/oh-$2-a$3-p$4.jsonl 2>&1 | grep "$FILTER" || log "run $2 A=$3 p$4 FAILED"
}
config() {  # cfg label
  log "start $2 ($1)"; stop_ours; start $1 || exit 1
  log "$2 warm-up (not measured)"
  python -m kvlease.bench.run $1 --agents 8 --workload-seed 1 --out results/oh-$2-warmup.jsonl 2>&1 \
    | grep "errors\|hit rate\|CPU offload" || log "warm-up FAILED"
  for P in 1 2 3; do for A in 16 24; do measure $1 $2 $A $P; done; done
}
config $STOCK stock
config $R/llama8b-awq-1024-offload20.json stock-off
config $R/llama8b-awq-1024-ttl2-reorder-mw5-offload20.json pin2-off
config $R/llama8b-awq-1024-ttl4-reorder-mw5-offload20.json pin4-off
log "sweep done"
