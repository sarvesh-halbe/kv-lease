set -e
source ~/kvlease-env/bin/activate
cd ~/kv-lease
for S in 2 3; do for A in 6 8 12; do
  echo "=== A=$A ws$S $(date +%T)"
  python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents $A --workload-seed $S --out results/llama8b-1024-agents-$A-ws$S.jsonl
done; done
echo "=== done $(date +%T)"
