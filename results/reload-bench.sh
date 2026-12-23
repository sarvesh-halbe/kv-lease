#!/bin/bash
# Job 2: reload microbenchmark on stock vLLM with 20 GiB offload and max_model_len 16368.
set -o pipefail
source ~/kvlease-env/bin/activate
cd ~/kv-lease
C=configs/runs/llama8b-awq-1024-ml16k-offload20.json
log() { echo "=== $* $(date +%T)"; }
[ -f results/server-8000.json ] && python -m kvlease.bench.serve $C --stop; sleep 3
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[ -z "$others" ] || { log "GPU busy ($others), not starting"; exit 1; }
log "start $C"
python -m kvlease.bench.serve $C > results/serve-last.out 2>&1 || { tail -5 results/serve-last.out; exit 1; }
L=$(python3 -c "import json;print(json.load(open('results/server-8000.json'))['log'])")
grep "GPU KV cache size" $L | cut -c60-200
log "bench"
timeout 3600 python -m kvlease.bench.reload_bench --lengths 1024 4096 15360 --repeats 5 --out results/reload-bench.jsonl
echo "bench exit $?"
echo "cudaHostRegister failures in log: $(grep -c "cudaHostRegister failed" $L)"
log "bench done"
