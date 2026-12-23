set -e
source ~/kvlease-env/bin/activate
cd ~/kv-lease
prev=configs/runs/llama8b-awq-1024-ttl0.json
for T in 1 2 4; do
  cfg=configs/runs/llama8b-awq-1024-ttl$T.json
  echo "=== T=$T stop $(date +%T)"
  python -m kvlease.bench.serve $prev --stop
  sleep 3
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  if [ -n "$others" ]; then echo "GPU not free: $others"; exit 1; fi
  echo "=== T=$T start $(date +%T)"
  python -m kvlease.bench.serve $cfg | head -2
  grep "GPU KV cache size\|num_gpu_blocks_override" $(python3 -c "import json;print(json.load(open(\"results/server-8000.json\"))[\"log\"])") | cut -c1-160
  echo "=== T=$T warm-up (not measured) $(date +%T)"
  python -m kvlease.bench.run $cfg --agents 8 --workload-seed 1 --out results/ttl$T-warmup.jsonl | grep "errors\|hit rate"
  for A in 6 8 12; do
    echo "=== T=$T A=$A $(date +%T)"
    python -m kvlease.bench.run $cfg --agents $A --workload-seed 1 --out results/ttl$T-agents-$A.jsonl | grep "errors\|hit rate\|KV pins"
  done
  prev=$cfg
done
echo "=== done $(date +%T)"
