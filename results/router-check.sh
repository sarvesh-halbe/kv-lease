#!/bin/bash
# Router check, as in docs/router-check-plan.md: warm-up (sticky, A=16, seed 4), then 12 runs.
set -e
cd ~/kv-lease-router
source ~/kvlease-env/bin/activate
OURS="1252116 1253088"
S=http://localhost:8001,http://localhost:8002
gpu_check() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    case " $OURS " in *" $p "*) ;; *) echo "=== other process on the GPU: $p, stopping"; exit 1;; esac
  done
}
run() {
  gpu_check
  echo "=== $1 A=$2 pause seed $3 $(date +%T)"
  python -m kvlease.bench.run configs/runs/llama3b-awq-1024-x2.json --servers $S --route $1 \
    --agents $2 --total-jobs 96 --pause-seed $3 --out results/route-$1-a$2-p$3.jsonl
}
run sticky 16 4
for a in 16 24; do
  run round-robin $a 1; run sticky $a 1
  run sticky $a 2;      run round-robin $a 2
  run round-robin $a 3; run sticky $a 3
done
echo "=== router check done $(date +%T)"
