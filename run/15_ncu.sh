#!/usr/bin/env bash
# Deep Nsight Compute = Jean Zay results/<gpu>_ncu (v2 grid): block level, one block, 1K / 8K / 32K tokens x batch 1 / 8
# x prefill / decode, every mixer. Empty L2 before each kernel (--cache-control all). Needs root on Jetson:
#   sudo -v && bash run/15_ncu.sh          (several hours: each kernel is replayed ~40 times)
# Differences from the H100 / A100 runs: dram__bytes_* does not exist on the Orin's integrated GPU, so the counters
# list below is filtered to what this GPU reports, and analysis/time_breakdown.py reads bytes as L2 read misses x 32.
# --clock-control none: clocks are already fixed by jetson_clocks (ncu's 'base' clock lock may not apply on Tegra).
source "$(dirname "$0")/common.sh"
OUT=results/jetson_ncu; mkdir -p $OUT
NCU=${NCU:-$(command -v ncu || ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)}
[ -x "$NCU" ] || { echo "ncu not found (Nsight Compute ships with JetPack: /opt/nvidia/nsight-compute/<ver>/ncu)"; exit 1; }
sudo -v || exit 1
PY=$VENV/bin/python
SUDO="sudo -E env PATH=$PATH LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} TRITON_CACHE_DIR=$TRITON_CACHE_DIR HOME=$HOME MIXSCOPE_ATTN=$MIXSCOPE_ATTN"
"$NCU" --version | tail -1

# counters: keep those this GPU has
$SUDO "$NCU" --query-metrics > $OUT/query_metrics.txt 2>&1
WANT="gpu__time_duration.sum dram__bytes_read.sum dram__bytes_write.sum lts__t_bytes.sum l1tex__t_bytes.sum
lts__t_sectors_srcunit_tex_op_read.sum lts__t_sectors_srcunit_tex_op_write.sum lts__t_sectors_srcunit_tex_op_red.sum
lts__t_sectors_srcunit_tex_op_atom.sum lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum lts__t_sector_hit_rate.pct
sm__inst_executed_pipe_tensor_op_hmma.sum smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"
METRICS=""
for m in $WANT; do grep -qw "^${m%.*}" $OUT/query_metrics.txt && METRICS="$METRICS,$m" || echo "not on this GPU: $m"; done
METRICS=${METRICS#,}
echo "$METRICS" > $OUT/metrics_used.txt
SECTIONS=""
$SUDO "$NCU" --list-sections > $OUT/sections.txt 2>&1
for s in SpeedOfLight SpeedOfLight_RooflineChart SpeedOfLight_HierarchicalTensorRooflineChart MemoryWorkloadAnalysis \
         MemoryWorkloadAnalysis_Tables WarpStateStats Occupancy LaunchStats SchedulerStats; do
  grep -qw "$s" $OUT/sections.txt && SECTIONS="$SECTIONS --section $s"
done
echo "sections:$SECTIONS"
echo "metrics: $METRICS"

clocks
for OP in ${OPS//,/ }; do
  case $OP in gqa|swa) AT=$MIXSCOPE_ATTN ;; *) AT=na ;; esac
  for PH in prefill decode; do for L in 1024 8192 32768; do for B in 1 8; do
    TAG=ncu_${OP}_${AT}_${PH}_${L}_${B}
    [ -s $OUT/$TAG.csv ] && continue
    log "ncu $TAG"
    sudo -v
    $SUDO "$NCU" --target-processes application-only --nvtx --nvtx-include "measure/" --cache-control all \
        --clock-control none $SECTIONS --metrics "$METRICS" -f -o $OUT/$TAG \
        $PY jetson/jetson_bench.py --ncu --level block --copies 1 --ops $OP --phases $PH --ctx $L --batch $B --out $OUT \
        > $OUT/$TAG.log 2>&1
    rc=$?
    if [ -s $OUT/$TAG.ncu-rep ]; then
      $SUDO "$NCU" -i $OUT/$TAG.ncu-rep --page raw --csv > $OUT/$TAG.csv 2>> $OUT/$TAG.log
    else
      log "ncu failed for $TAG (rc=$rc), see $OUT/$TAG.log"
    fi
  done; done; done
done
sudo chown -R "$(id -u):$(id -g)" $OUT "$TRITON_CACHE_DIR" results/.point_in_progress.json 2>/dev/null
python harness/analysis/ncu_parse.py $OUT/ncu_*.csv --out $OUT/ncu_kernels.csv
log "ncu done"
