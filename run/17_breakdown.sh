#!/usr/bin/env bash
# Where the time goes (weights / activations / KV / state / not explained), per kernel and per step, from the main
# sweep's kernel tables and the ncu counters. Same method as TIME_BREAKDOWN.md on the H100 / A100.
source "$(dirname "$0")/common.sh"
BW=${MIXSCOPE_PEAK_BW_GBS:?set MIXSCOPE_PEAK_BW_GBS (datasheet peak, GB/s): 102.4 for the 8 GB Orin Nano Super}
LABEL=${LABEL:-"$(tr -d '\0' < /proc/device-tree/model | sed 's/NVIDIA //; s/Engineering Reference //; s/Developer Kit/DK/')"}
python analysis/time_breakdown.py --main results/jetson_main --ncu results/jetson_ncu --bw-gbs "$BW" \
       --label "$LABEL" --out results/jetson_breakdown 2>&1 | tee results/jetson_breakdown.log
