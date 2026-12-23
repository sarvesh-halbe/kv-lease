#!/bin/bash
# Overnight: pause seeds 1-3, paired with stock on each seed.
# Fixed configs: one server start per config, one A=8 warm-up with default pauses, then all
# its cells (exp and mix share the server). Adaptive: restart, A=8 warm-up on pause seed 4
# (same pause distribution as the measured run), one measured run, repeat.
# OFFLOAD=1 adds stock + offload and pin + reorder + offload at A=8 and 12 (exp pauses).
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
FILTER="errors\|hit rate\|KV pins\|adaptive TTL\|queue\|TTFT\|CPU offload\|Error"
measure() {  # cfg label dist A P
  local cfg=$1 label=$2 dist=$3 A=$4 P=$5
  log "$label $dist A=$A pause seed $P"
  python -m kvlease.bench.run $cfg --agents $A --workload-seed 1 --pause-seed $P --pause-dist $dist \
    --out results/ov-$label-$dist-a$A-p$P.jsonl 2>&1 | grep "$FILTER" || log "run $label $dist A=$A p$P FAILED"
}
warmup() {  # cfg label [pause args]
  local cfg=$1 label=$2; shift 2
  log "$label warm-up (not measured) $*"
  python -m kvlease.bench.run $cfg --agents 8 --workload-seed 1 "$@" \
    --out results/ov-$label-warmup-$(date +%H%M%S).jsonl 2>&1 | grep "errors\|hit rate" || log "warm-up FAILED"
}
fixed() {  # cfg label "dist:A ..." : one server, one warm-up, every cell for P in 1..3
  local cfg=$1 label=$2 cells=$3
  log "start $label ($cfg)"; stop_ours; start $cfg || exit 1
  warmup $cfg $label
  for P in 1 2 3; do for c in $cells; do measure $cfg $label ${c%%:*} ${c##*:} $P; done; done
}
adaptive() {  # cfg label "dist:A ..." : restart + seed-4 warm-up before every measured run
  local cfg=$1 label=$2 cells=$3
  for P in 1 2 3; do for c in $cells; do
    local dist=${c%%:*} A=${c##*:}
    log "start $label for $dist A=$A p$P"; stop_ours; start $cfg || exit 1
    warmup $cfg $label --pause-seed 4 --pause-dist $dist
    measure $cfg $label $dist $A $P
  done; done
}

EXP="exp:6 exp:8 exp:12 exp:16"
fixed    $STOCK                                  stock      "$EXP mix:8 mix:12"
fixed    $R/llama8b-awq-1024-ttl2-reorder.json   c2s        "$EXP"
fixed    $R/llama8b-awq-1024-ttl4-reorder.json   best-t4    "exp:6"
fixed    $R/llama8b-awq-1024-ttl1-reorder.json   best-t1    "exp:8 mix:8"
fixed    $R/llama8b-awq-1024-ttl0.5-reorder.json best-t0.5  "exp:12 exp:16 mix:12"
if [ "$OFFLOAD" = 1 ]; then
  fixed  $R/llama8b-awq-1024-offload20.json                 stock-off      "exp:8 exp:12"
  fixed  $R/llama8b-awq-1024-ttl1-reorder-offload20.json    best-t1-off    "exp:8"
  fixed  $R/llama8b-awq-1024-ttl0.5-reorder-offload20.json  best-t0.5-off  "exp:12"
fi
adaptive $R/llama8b-awq-1024-adaptive.json             adaptive    "$EXP"
adaptive $R/llama8b-awq-1024-adaptive-reorder.json     adaptive-r  "$EXP mix:8 mix:12"
adaptive $R/llama8b-awq-1024-adaptive-reorder-mw5.json adaptive-r-mw5 "exp:12"
log "overnight done"
