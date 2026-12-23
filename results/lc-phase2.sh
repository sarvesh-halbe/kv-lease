source ~/kv-lease/results/lc-common.sh
F=~/vllm-kvlease
restore_fork() { git -C $F checkout -q ttl-adaptive && log "fork back on $(git -C $F rev-parse --abbrev-ref HEAD) $(git -C $F rev-parse --short HEAD)"; }
log "phase 2"
run $S16 2 lc-stock-p2
run $S16 3 lc-stock-p3
stop_ours
for pair in "off:$OFF" "t2-off:$T2"; do
  tag=${pair%%:*}; cfg=${pair#*:}
  start $cfg || exit 1
  run $cfg 4 lc-$tag-warmup
  for P in 1 2 3; do run $cfg $P lc-$tag-p$P; done
  stop_ours
done
# Adaptive needs the fork on ttl-offload-aware; checks as in docs/offload-aware-plan.md.
[ -z "$(git -C $F status --porcelain --untracked-files=no)" ] || { log "fork has local changes"; exit 1; }
trap restore_fork EXIT
git -C $F checkout -q --detach bb3a36c6edc74fd8a270e0a3f41b40fbaf925bbc || exit 1
log "fork at $(git -C $F rev-parse --short HEAD)"
~/kvlease-ttl-env/bin/python -c "import vllm; print(vllm.__file__)"
B=$(~/kvlease-ttl-env/bin/python -c "import argparse; from vllm.engine.arg_utils import EngineArgs as E; print(E.add_cli_args(argparse.ArgumentParser()).parse_args(['--kv-pin-benefit','auto']).kv_pin_benefit)" 2>/dev/null | tail -1)
[ "$B" = auto ] || { log "kv-pin-benefit check failed: $B"; exit 1; }
for P in 1 2 3; do
  start $ADAPT || exit 1
  run $ADAPT 4 lc-adapt-off-p$P-warmup
  run $ADAPT $P lc-adapt-off-p$P
  stop_ours
done
log "SWEEP DONE"
