set -e
source ~/kvlease-env/bin/activate
cd ~/kv-lease
run() {
  echo "=== A=$1 r$2 $(date +%T)"
  python -m kvlease.bench.run configs/runs/llama8b-awq-1024.json --agents $1 --workload-seed 1 --out results/llama8b-1024-agents-$1-r$2.jsonl
}
run 6 1
for R in 2 3; do for A in 4 6 8 12 16; do run $A $R; done; done
echo "=== done $(date +%T)"
