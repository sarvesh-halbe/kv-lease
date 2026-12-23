#!/bin/bash
# Queue term check, no offload: stock, T = 2 + reorder, adaptive + reorder with the queue term
# off and on (no cap). A = 12 and 16, pause seeds 1-3, exponential pauses. Run order as overnight-1:
# fixed configs get one start and one A = 8 warm-up; adaptive gets a fresh server and an A = 8
# warm-up on pause seed 4 before every measured run. Restores the fork checkouts and the stock
# server in ~/kv-lease at the end, whatever happens.
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease-aq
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
start() {  # cfg label
  gpu_free || { log "GPU not free after 30 min, not starting $1"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  local slog=$(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])")
  echo "$2 $slog" >> results/aq-server-logs.txt
  grep "GPU KV cache size" $slog | cut -c60-200
}
finish() {
  log "restoring"
  stop_ours
  for d in vllm-kvlease vllm-kvlease-adaptive; do
    f=results/fork-orig-branch.txt; [ $d = vllm-kvlease-adaptive ] && f=results/fork-test-orig-branch.txt
    b=$(head -1 $f); [ "$b" = HEAD ] && b=$(sed -n 2p $f)
    git -C ~/$d checkout -q "$b" && log "$d back on $b ($(git -C ~/$d rev-parse --short HEAD))"
  done
  cd ~/kv-lease
  gpu_free && python -m kvlease.bench.serve $STOCK > results/serve-last.out 2>&1 && log "stock server up" || log "stock server NOT started"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
}
trap finish EXIT
FILTER="errors\|hit rate\|KV pins\|adaptive TTL\|queue\|TTFT\|Error"
measure() {  # cfg label A P
  log "$2 A=$3 pause seed $4"
  python -m kvlease.bench.run $1 --agents $3 --workload-seed 1 --pause-seed $4 \
    --out results/aq-$2-a$3-p$4.jsonl 2>&1 | grep "$FILTER" || log "run $2 A=$3 p$4 FAILED"
}
warmup() {  # cfg label tag [pause args]
  local cfg=$1 label=$2 tag=$3; shift 3
  log "$label warm-up (not measured) $*"
  python -m kvlease.bench.run $cfg --agents 8 --workload-seed 1 "$@" \
    --out results/aq-$label-$tag-warmup.jsonl 2>&1 | grep "errors\|hit rate" || log "warm-up FAILED"
}
fixed() {  # cfg label
  log "start $2 ($1)"; stop_ours; start $1 $2 || exit 1
  warmup $1 $2 fixed
  for P in 1 2 3; do for A in 12 16; do measure $1 $2 $A $P; done; done
}
adaptive() {  # cfg label
  for P in 1 2 3; do for A in 12 16; do
    log "start $2 for A=$A p$P"; stop_ours; start $1 $2-a$A-p$P || exit 1
    warmup $1 $2 a$A-p$P --pause-seed 4
    measure $1 $2 $A $P
  done; done
}

log "stopping the stock server in ~/kv-lease"
(cd ~/kv-lease && python -m kvlease.bench.serve $STOCK --stop); sleep 5
fixed    $STOCK                                     stock
fixed    $R/llama8b-awq-1024-ttl2-reorder.json      t2
adaptive $R/llama8b-awq-1024-adaptive-qoff-reorder.json  qoff
adaptive $R/llama8b-awq-1024-adaptive-q-reorder.json     qon
log "sweep done"
