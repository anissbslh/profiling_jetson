#!/usr/bin/env bash
# Main sweep = Jean Zay results/<gpu>_main2: every mixer x op / block / model level (model level adds the 1:1, 3:1,
# 7:1 hybrids with GQA), prefill and decode, 128 .. 64K tokens, prefill batch 1-8, decode batch 1-64, latency (eager
# and CUDA graph), memory split, kernel table, energy (3 s loop per point). Points that do not fit in memory are
# recorded 'oom' and longer contexts at that batch are skipped, as on the A100.
# Resumable: just run it again. Expect roughly 1-2 days in total; op and block levels first, model level last.
source "$(dirname "$0")/common.sh"
OUT=results/jetson_main
clocks
for LEVEL in op block model; do
  for OP in ${OPS//,/ }; do
    log "main $LEVEL $OP decode"
    resume $BENCH --level $LEVEL --ops $OP --phases decode --decode-batch 1,2,4,8,16,32,64 --energy 3 --out $OUT
    log "main $LEVEL $OP prefill"
    resume $BENCH --level $LEVEL --ops $OP --phases prefill --batch 1,2,4,8 --energy 3 --out $OUT
  done
done
log "main sweep done"
