#!/bin/bash
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease
STOCK=configs/runs/llama8b-awq-1024.json
C=configs/runs/llama8b-awq-1024-offload20.json
log() { echo "=== $* $(date +%T)"; }
stop_ours() { [ -f results/server-8000.json ] && python -m kvlease.bench.serve $STOCK --stop; sleep 3; }
start() {
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { log "GPU busy, not starting $1"; return 1; }
  python -m kvlease.bench.serve $1 > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; return 1; }
  head -2 results/serve-last.out | cut -c1-300
}
finish() { log "restoring stock server"; stop_ours; start $STOCK && log "stock server up" || log "stock server NOT started"; }
trap finish EXIT
log "start offload20"; stop_ours; start $C || exit 1
L=$(python3 -c "import json;print(json.load(open(\"results/server-8000.json\"))[\"log\"])")
grep -i "offload\|cudaHostRegister\|GPU KV cache size\|num_gpu_blocks_override" $L | cut -c60-220 | head -12
log "warm-up A=8 (not measured)"
python -m kvlease.bench.run $C --agents 8 --workload-seed 1 --out results/offload-warmup.jsonl 2>&1 | grep "errors\|hit rate\|CPU offload\|Error"
log "A=12 pause seed 1"
python -m kvlease.bench.run $C --agents 12 --workload-seed 1 --pause-seed 1 --out results/offload-a12-p1.jsonl 2>&1 | grep "errors\|hit rate\|CPU offload\|TTFT\|Error"
log "check"
python -m kvlease.bench.check_offload results/abl-stock-a12-p1.jsonl results/offload-a12-p1.jsonl; echo "check exit $?"
echo "cudaHostRegister failures in log: $(grep -c "cudaHostRegister failed" $L)"
