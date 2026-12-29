#!/usr/bin/env bash
# Released checkpoints = Jean Zay results/<gpu>_val5: TTFT, TPOT and peak memory with Hugging Face (GPU busy time,
# static-cache CUDA graph, eager). Only models whose bf16 weights leave room in 8 GB shared memory; the 3B-8B models of the
# A100 / H100 list (SmolLM3-3B, Qwen3-4B, Qwen3.5-4B, Qwen3-8B) do not fit. Needs internet (Hugging Face downloads,
# about 12 GB in ~/.cache/huggingface).
source "$(dirname "$0")/common.sh"
OUT=results/jetson_val
MODELS=${MODELS:-"Qwen/Qwen3-0.6B Qwen/Qwen3.5-0.8B allenai/OLMo-2-0425-1B Zyphra/Zamba2-1.2B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen3-1.7B Qwen/Qwen3.5-2B"}
CTX=${CTX:-128,256,512,1024,2048,4096,8192,16384}
clocks
for M in $MODELS; do
  for MODE in ${MODES:-gpu_busy static_graph eager}; do
    for B in 1 2 4; do
      log "validate $M $MODE B=$B"
      python jetson/jetson_validate.py --models $M --mode $MODE --batch $B --ctx $CTX --out $OUT \
        || log "validate $M $MODE B=$B exited $?"
    done
  done
done
log "validate done"
