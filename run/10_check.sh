#!/usr/bin/env bash
# Step 3: what works here (Triton, SDPA, every mixer: prefill/decode agreement), practical memory bandwidth.
# Writes results/jetson_capabilities.json and results/jetson_ops.txt (the mixers the next scripts will run).
source "$(dirname "$0")/common.sh"
clocks
log "check_env start"
python jetson/check_env.py "$@" 2>&1 | tee results/check_env.log
log "check_env done: $(cat results/jetson_ops.txt 2>/dev/null)"
