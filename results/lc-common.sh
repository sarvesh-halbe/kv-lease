# Shared helpers for the long-context overnight sweep. Sourced, not run.
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease
R=configs/runs
STOCK=$R/llama8b-awq-1024.json
S16=$R/llama8b-awq-1024-ml16k.json
OFF=$R/llama8b-awq-1024-ml16k-offload20.json
T2=$R/llama8b-awq-1024-ml16k-ttl2-reorder-mw5-offload20.json
ADAPT=$R/llama8b-awq-1024-ml16k-adaptive-reorder-mw5-offload20.json
LIMIT=2100
log() { echo "=== $* $(date +%T)"; }
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
stop_ours() { [ -f results/server-8000.json ] && python -m kvlease.bench.serve $STOCK --stop; sleep 3; }
start() {
  gpu_free || { log "GPU not free: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  log "started $1"
  grep "GPU KV cache size" $(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])") | cut -c60-200
}
# run CFG PAUSE_SEED NAME: one run at A = 8; stops the sweep if it passes the limit or fails.
run() {
  log "run $3"
  timeout $LIMIT python -m kvlease.bench.run $1 --agents 8 --workload-seed 1 --pause-seed $2 \
    --like configs/longctx.json --out results/$3.jsonl 2>&1 | grep -v "^ \|^{\|^}"
  local rc=${PIPESTATUS[0]}
  log "run $3 exit $rc"
  if [ $rc -ne 0 ]; then
    [ $rc -eq 124 ] && log "LIMIT: $3 passed $LIMIT s" || log "FAILED: $3"
    stop_ours; exit 1
  fi
}
