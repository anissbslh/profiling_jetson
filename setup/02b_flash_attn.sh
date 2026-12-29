#!/usr/bin/env bash
# Optional: FlashAttention-2 2.8.3 compiled on the board, so attention runs the SAME library as on the A100
# (flash_attn_with_kvcache for decode, fused RoPE). Without it the harness uses --attn sdpa (PyTorch's own
# FlashAttention-2 kernels), which is fine for every result except a like-for-like attention-kernel comparison.
#   tmux new -s fa;  bash setup/02b_flash_attn.sh 2>&1 | tee results/setup_flash_attn.log
# Cost: several hours on an Orin Nano (one nvcc at a time; each needs 3-6 GB, so keep the 16 GB swap from step 1).
# Only sm_80 code is built: it runs on the Orin's sm_87 (same major version).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source "${VENV:-$HOME/venvs/mixscope}/bin/activate"
export CUDA_HOME=${CUDA_HOME:-$(ls -d /usr/local/cuda-1* 2>/dev/null | sort -V | tail -1)}
export PATH=$CUDA_HOME/bin:$PATH
swapon --show | grep -q . || { echo "no swap: run setup/01_system.sh first"; exit 1; }
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=1 NVCC_THREADS=1 \
  pip install --no-build-isolation --no-cache-dir -v "flash-attn==2.8.3" 2>&1 | grep -E "Building|error|Successfully|nvcc" | tail -40
python - <<'EOF'
import torch
from flash_attn import flash_attn_func, flash_attn_with_kvcache
q = torch.randn(1, 128, 16, 128, device="cuda", dtype=torch.bfloat16); k = torch.randn(1, 128, 8, 128, device="cuda", dtype=torch.bfloat16)
o = flash_attn_func(q, k, k, causal=True); torch.cuda.synchronize(); print("flash_attn OK", tuple(o.shape))
EOF
echo "if OK: run the benchmarks with MIXSCOPE_ATTN=fa2 (or both: MIXSCOPE_ATTN=fa2 then the default sdpa)"
