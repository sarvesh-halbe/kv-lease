#!/bin/bash
# Long-context A check: stock with max_model_len 16384, longctx workload, one run at A=$1, seed 1.
# Not measured (it is also the stock server's warm-up). 15-minute limit per run.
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
FILTER="errors\|hit rate\|KV pins\|queue\|TTFT\|CPU offload\|Error"
A=${1:-8}
C=$R/llama8b-awq-1024-ml16k.json
if [ "$2" != keep ]; then log "start stock-ml16k"; stop_ours; start $C || exit 1; fi
log "check A=$A pause seed 1"
timeout 900 python -m kvlease.bench.run $C --agents $A --workload-seed 1 --pause-seed 1 --like configs/longctx.json \
  --out results/lc-check-stock-a$A-p1.jsonl 2>&1 | grep "$FILTER"
echo "exit ${PIPESTATUS[0]}"
log "check done"
