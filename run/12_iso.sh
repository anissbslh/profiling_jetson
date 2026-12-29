#!/usr/bin/env bash
# Same-parameter control = Jean Zay results/<gpu>_iso2: the MLP of each linear mixer's block is resized so the block
# has the parameter count of a GQA block. Block and model level, 1K-32K tokens, batch 1 and 8.
source "$(dirname "$0")/common.sh"
OUT=results/jetson_iso
LIN=$(for o in gdn gdn2 kda mamba2 mamba3; do has_op $o && printf "%s," $o; done); LIN=${LIN%,}
clocks
for LEVEL in block model; do
  log "iso $LEVEL $LIN"
  resume $BENCH --level $LEVEL --ops "$LIN" --iso-params --ctx 1024,2048,4096,8192,16384,32768 \
         --batch 1,8 --decode-batch 1,8 --out $OUT
done
log "iso done"
