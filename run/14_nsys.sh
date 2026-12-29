#!/usr/bin/env bash
# Timelines with Nsight Systems = Jean Zay results/<gpu>_nsys: block level, 1K / 8K / 32K tokens x batch 1 / 8,
# prefill and decode: time per sub-operation (NVTX), kernels vs memcpy/memset vs launch gaps vs CPU.
# Nsight Systems ships with JetPack (/opt/nvidia/nsight-systems/...); no root needed with CPU sampling off.
source "$(dirname "$0")/common.sh"
OUT=results/jetson_nsys; mkdir -p $OUT
NSYS=${NSYS:-$(command -v nsys || ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)}
[ -x "$NSYS" ] || { echo "nsys not found (sudo apt install nsight-systems-<version> or nvidia-jetpack)"; exit 1; }
"$NSYS" --version
clocks
for OP in ${OPS//,/ }; do
  REP=$OUT/nsys_block_$OP
  [ -s $REP.sqlite ] && continue
  log "nsys $OP"
  "$NSYS" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node \
      --force-overwrite=true -o $REP \
      python jetson/jetson_bench.py --trace --level block --ops $OP --ctx 1024,8192,32768 --batch 1,8 --out $OUT \
      > $REP.log 2>&1 || log "nsys $OP exited $? (see $REP.log)"
  [ -s $REP.nsys-rep ] && "$NSYS" export --type sqlite --force-overwrite=true -o $REP.sqlite $REP.nsys-rep >> $REP.log 2>&1
done
python harness/analysis/nsys_parse.py $OUT/nsys_block_*.sqlite --out $OUT/nsys_summary.csv
log "nsys done"
