set -e
cd ~/kv-lease-offload-aware && source ~/kvlease-env/bin/activate
STOCK=configs/runs/llama8b-awq-1024-offload20.json
ADAPT=configs/runs/llama8b-awq-1024-adaptive-reorder-mw5-offload20.json
T2=configs/runs/llama8b-awq-1024-ttl2-reorder-mw5-offload20.json
run() { python -m kvlease.bench.run "$1" --agents "$2" --workload-seed 1 --pause-seed "$3" --out "results/$4.jsonl"; }
# If anything fails, stop the server this script started.
CUR=; trap '[ -n "$CUR" ] && python -m kvlease.bench.serve "$CUR" --stop' EXIT
start() { CUR=$1; python -m kvlease.bench.serve "$1"; }
stop() { python -m kvlease.bench.serve "$1" --stop; CUR=; }
# Fixed configs learn nothing: one server start, one unmeasured warm-up.
for pair in "stock-off:$STOCK" "t2-off:$T2"; do
  tag=${pair%%:*}; cfg=${pair#*:}
  start "$cfg"
  run "$cfg" 8 4 "oa-$tag-warmup"
  for A in 12 16; do for P in 1 2 3; do run "$cfg" $A $P "oa-$tag-a$A-p$P"; done; done
  stop "$cfg"
done
# Adaptive learns: a fresh server, a warm-up on pause seed 4, then one measured run.
for A in 12 16; do for P in 1 2 3; do
  start "$ADAPT"
  run "$ADAPT" $A 4 "oa-adapt-off-a$A-p$P-warmup"
  run "$ADAPT" $A $P "oa-adapt-off-a$A-p$P"
  stop "$ADAPT"
done; done
# Added: 2 GiB offload at A = 12, same run-order rules.
STOCK2=configs/runs/llama8b-awq-1024-offload2.json
ADAPT2=configs/runs/llama8b-awq-1024-adaptive-reorder-mw5-offload2.json
start "$STOCK2"
run "$STOCK2" 8 4 "oa-stock-off2-warmup"
for P in 1 2 3; do run "$STOCK2" 12 $P "oa-stock-off2-a12-p$P"; done
stop "$STOCK2"
for P in 1 2 3; do
  start "$ADAPT2"
  run "$ADAPT2" 12 4 "oa-adapt-off2-a12-p$P-warmup"
  run "$ADAPT2" 12 $P "oa-adapt-off2-a12-p$P"
  stop "$ADAPT2"
done
echo SWEEP DONE
