#!/bin/bash
# Offload pressure: --kv-offloading-size 2, 4, 8, 16 GiB at A=12, exp pauses, pause seeds 1-3.
# Configs: stock + offload, pin + reorder + offload (T=2, max-wait 5 s). Stock pairs are
# overnight-1's ov-stock-exp-a12-p{1,2,3}. One server start and one A=8 warm-up (default pauses)
# per config. Safety check after the first run (stock + offload 2 GiB, seed 1): stop unless the
# CPU cache shows pressure. Leaves the stock server running at the end, whatever happens.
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
measure() {  # cfg label P
  log "$2 A=12 pause seed $3"
  python -m kvlease.bench.run $1 --agents 12 --workload-seed 1 --pause-seed $3 \
    --out results/op-$2-a12-p$3.jsonl 2>&1 | grep "$FILTER" || log "run $2 p$3 FAILED"
}
gauges() { curl -s localhost:8000/metrics | grep "^vllm:kv_offload_\(cpu_cache\|allocation_failure\|stores_skipped\)" | sed 's/{.*}//'; }
safety() {  # $1 = results file of stock + offload 2 GiB, seed 1
  log "safety check"
  gauges | tee results/op-safety-gauges.txt
  python - $1 <<'PY'
import sys
from kvlease.bench.metrics import summarize
v = summarize(sys.argv[1])["server"]
st, ld, hit = v["offload_store_bytes"] / 2**30, v["offload_load_bytes"] / 2**30, 100 * v["total_hit_rate"]
print(f"stored {st:.2f} GiB, loaded {ld:.2f} GiB, CPU hits {v['cpu_hits']:.0f}, GPU + CPU hit rate {hit:.1f}% (20 GiB check: 74.6%)")
ok = st >= 6.0 and hit < 74.6
print("safety", "PASS" if ok else "FAIL: no sign of CPU pressure")
sys.exit(0 if ok else 1)
PY
}
config() {  # cfg label [safety]
  log "start $2 ($1)"; stop_ours; start $1 || exit 1
  log "$2 warm-up (not measured)"
  python -m kvlease.bench.run $1 --agents 8 --workload-seed 1 --out results/op-$2-warmup.jsonl 2>&1 \
    | grep "errors\|hit rate\|CPU offload" || log "warm-up FAILED"
  for P in 1 2 3; do
    measure $1 $2 $P
    if [ "$3" = safety ] && [ $P = 1 ]; then safety results/op-$2-a12-p1.jsonl || exit 1; fi
  done
}
config $R/llama8b-awq-1024-offload2.json stock-off2 safety
config $R/llama8b-awq-1024-ttl2-reorder-mw5-offload2.json pin-off2
for N in 4 8 16; do
  config $R/llama8b-awq-1024-offload$N.json stock-off$N
  config $R/llama8b-awq-1024-ttl2-reorder-mw5-offload$N.json pin-off$N
done
log "sweep done"
