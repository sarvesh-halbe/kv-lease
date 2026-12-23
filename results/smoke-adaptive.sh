#!/bin/bash
# Smoke: adaptive + reorder at A=8 pause seed 1 (restart, warm-up on pause seed 4), then
# fixed T=1 + reorder on the same fork build at A=8 pause seed 1 (warm-up as in ablation 1).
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
    echo "GPU busy: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr "\n" " ")"
    sleep 60
  done
  return 1
}
stop_ours() { [ -f results/server-8000.json ] && python -m kvlease.bench.serve $STOCK --stop; sleep 3; }
start() {
  gpu_free || { log "GPU not free after 30 min, not starting $1"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  head -2 results/serve-last.out | cut -c1-250
  grep "num_gpu_blocks_override\|GPU KV cache size\|kv-pin-policy\|ignores" \
    $(python3 -c "import json;print(json.load(open(\"results/server-8000.json\"))[\"log\"])") | cut -c60-200
}
finish() { log "restoring stock server"; stop_ours; start $STOCK && log "stock server up" || log "stock server NOT started"; }
trap finish EXIT
run() {  # cfg out args...
  local cfg=$1 out=$2; shift 2
  python -m kvlease.bench.run $cfg --workload-seed 1 --out $out "$@" 2>&1 \
    | grep "generated\|errors\|hit rate\|KV pins\|pinned blocks\|queue\|TTFT\|adaptive\|Error" || { log "run $out FAILED"; exit 1; }
}

log "start adaptive-reorder"
stop_ours; start $R/llama8b-awq-1024-adaptive-reorder.json || exit 1
curl -s localhost:8000/metrics | grep -c "^vllm:kv_pin_chosen_ttl_seconds_bucket\|^vllm:kv_pin_skipped_cost_total" \
  | grep -qv "^0$" || { log "fork has no adaptive metrics; stopping"; exit 1; }
log "adaptive-reorder warm-up A=8 pause seed 4 (not measured)"
run $R/llama8b-awq-1024-adaptive-reorder.json results/smoke-adaptive-reorder-warmup.jsonl --agents 8 --pause-seed 4
log "adaptive-reorder A=8 pause seed 1"
run $R/llama8b-awq-1024-adaptive-reorder.json results/smoke-adaptive-reorder-a8-p1.jsonl --agents 8 --pause-seed 1

log "start fixed t1-reorder"
stop_ours; start $R/llama8b-awq-1024-ttl1-reorder.json || exit 1
log "fixed t1-reorder warm-up A=8 (not measured)"
run $R/llama8b-awq-1024-ttl1-reorder.json results/smoke-fixed-t1-reorder-warmup.jsonl --agents 8
log "fixed t1-reorder A=8 pause seed 1"
run $R/llama8b-awq-1024-ttl1-reorder.json results/smoke-fixed-t1-reorder-a8-p1.jsonl --agents 8 --pause-seed 1
log "smoke done"
