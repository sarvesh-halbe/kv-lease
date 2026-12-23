set -e
source ~/kvlease-env/bin/activate
cd ~/kv-lease
for A in 4 8 12 16; do
  echo "=== A=$A $(date +%T)"
  python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents $A --workload-seed 1 --out results/llama8b-1024-agents-$A.jsonl
done
echo "=== done $(date +%T)"
