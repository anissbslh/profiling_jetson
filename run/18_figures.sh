#!/usr/bin/env bash
# All result figures (the same set as for the A100 / H100), from the folders written by the previous steps.
# A figure whose data is missing is skipped with a message. Output: results/figures/f01_*.png ... f18_*.png
source "$(dirname "$0")/common.sh"
LABEL=${LABEL:-"$(tr -d '\0' < /proc/device-tree/model 2>/dev/null | sed 's/NVIDIA //; s/Engineering Reference //; s/Developer Kit/DK/')"}
MEM=${MIXSCOPE_MEM_GB:-$(python -c "import torch; print(round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))")}
python analysis/figures.py --results results --prefix jetson --label "$LABEL" --mem-gb "$MEM" \
       ${MIXSCOPE_PEAK_BW_GBS:+--peak-bw $MIXSCOPE_PEAK_BW_GBS} --out results/figures "$@" 2>&1 | tee results/figures.log
