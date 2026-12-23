source ~/kv-lease/results/lc-common.sh
log "phase 1"
stop_ours
start $S16 || exit 1
run $S16 4 lc-stock-warmup
run $S16 1 lc-stock-p1
log "PHASE1 DONE (stock server left running)"
