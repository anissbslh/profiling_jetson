#!/usr/bin/env bash
# Mixer design-space sweep = Jean Zay results/<gpu>_dse2: per linear mixer, heads / head or state dimension / chunk
# size / expansion, block level, 1K / 8K / 32K tokens, batch 1 and 8 (40 configurations, same tags as the A100).
source "$(dirname "$0")/common.sh"
OUT=results/jetson_dse
GRID="--ctx 1024,8192,32768 --batch 1,8 --decode-batch 1,8"
DELTA=("" "lin_expand_v=2" "lin_head_dim=256" "lin_head_dim=64" "lin_heads=32" "lin_heads=32 lin_head_dim=64" "lin_heads=8" "lin_heads=8 lin_head_dim=256")
M2=("" "ssm_chunk=128" "ssm_chunk=64" "ssm_expand=1" "ssm_head_dim=128" "ssm_head_dim=32" "ssm_state=256" "ssm_state=64")
M3=("" "m3_chunk=128" "m3_chunk=32" "ssm_expand=1" "ssm_head_dim=128" "ssm_head_dim=32" "ssm_state=256" "ssm_state=64")
run_cfg() {   # $1 = op, $2 = space-separated key=value overrides ("" = base)
  local op=$1 sets="" tag=""
  for kv in $2; do sets="$sets --set $kv"; tag="${tag}_${kv/=/}"; done
  [ -z "$tag" ] && tag="_base"
  log "dse $op$tag"
  resume $BENCH --level block --ops $op $sets --tag $tag $GRID --out $OUT
}
clocks
for OP in gdn kda gdn2; do has_op $OP && for c in "${DELTA[@]}"; do run_cfg $OP "$c"; done; done
has_op mamba2 && for c in "${M2[@]}"; do run_cfg mamba2 "$c"; done
has_op mamba3 && for c in "${M3[@]}"; do run_cfg mamba3 "$c"; done
log "dse done"
